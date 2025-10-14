class Buffer {
	constructor(width, height, kind, handle) {
		this.kind = kind;
		this.width = width;
		this.height = height;
		if (kind === "data") {
			this.handle = handle;
		} else {
			this.img_buf = handle[0];
			this.staging_in = handle[1];
			this.staging_out = handle[2];
		}
	}

	bytes_size() {
		return this.width * this.height * 4;
	}

	work_size() {
		return this.width * this.height;
	}
}

class Evaluator {
	constructor() {
		if (!navigator.gpu) {
			alert("WebGPU not supported by your browser!");
			throw new Error("WebGPU not supported");
		}
		this.init().then(() => { });
	}

	async init() {
		const adapter = await navigator.gpu.requestAdapter();
		this.device = await adapter.requestDevice();
		this.data_pool = new Map();
		this.img_pool = new Map();

		this.clear = this.device.createShaderModule({
			code: Evaluator.clear_kernel,
		});
		this.clear_layout = this.device.createBindGroupLayout({
			entries: [
				{
					binding: 0,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
			]
		})

		this.zero = this.device.createShaderModule({
			code: Evaluator.zero_kernel,
		});
		this.zero_layout = this.device.createBindGroupLayout({
			entries: [
				{
					binding: 0,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
			]
		});

		this.add_assign = this.device.createShaderModule({
			code: Evaluator.add_assign_kernel,
		});
		this.add_assign_layout = this.device.createBindGroupLayout({
			entries: [
				{
					binding: 0,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
				{
					binding: 1,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "read-only-storage" },
				},
			]
		});

		this.split = this.device.createShaderModule({
			code: Evaluator.split_kernel,
		});
		this.split_layout = this.device.createBindGroupLayout({
			entries: [
				{
					binding: 0,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "read-only-storage" },
				},
				{
					binding: 1,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
				{
					binding: 2,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
				{
					binding: 3,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
			]
		});

		this.merge = this.device.createShaderModule({
			code: Evaluator.merge_kernel,
		});
		this.merge_layout = this.device.createBindGroupLayout({
			entries: [
				{
					binding: 0,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
				{
					binding: 1,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "read-only-storage" },
				},
			]
		});

		this.conv2d = this.device.createShaderModule({
			code: Evaluator.conv2d_kernel,
		});
		this.conv2d_cfg = this.device.createBuffer({
			label: "u_cfg_buf",
			size: 4 * 4,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
		this.conv2d_layout = this.device.createBindGroupLayout({
			entries: [
				{
					binding: 0,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "read-only-storage" },
				},
				{
					binding: 1,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "read-only-storage" },
				},
				{
					binding: 2,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "storage" },
				},
				{
					binding: 3,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "uniform" },
				},
			]
		});
	}

	request_data_buffer(width, height) {
		console.log(`request_data_buffer(${width}, ${height})`);
		const size = width * height * 4;
		if (!this.data_pool.has(size)) {
			this.data_pool.set(size, []);
		}
		const pool = this.data_pool.get(size);
		if (pool.length > 0) {
			return pool.pop();
		}
		const handle = this.device.createBuffer({
			size,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		const buf = new Buffer(width, height, "data", handle);
		return buf;
	}

	request_img_buffer(width, height) {
		const size = width * height * 4;
		console.log(`request_img_buffer(${width}, ${height})`);
		if (!this.img_pool.has(size)) {
			this.img_pool.set(size, []);
		}
		const pool = this.img_pool.get(size);
		if (pool.length > 0) {
			return pool.pop();
		}
		const handle = this.device.createBuffer({
			size,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		});
		const staging_out = this.device.createBuffer({
			size,
			usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
		});
		const staging_in = this.device.createBuffer({
			size,
			usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.MAP_WRITE,
		});
		const buf = new Buffer(width, height, "img", [handle, staging_in, staging_out]);
		return buf;
	}

	give_up_buffer(buf) {
		console.log(`give_up_buffer(${buf.width}, ${buf.height}, ${buf.kind})`);
		if (buf.kind === "data") {
			this.data_pool.get(buf.bytes_size()).push(buf);
		} else {
			this.img_pool.get(buf.bytes_size()).push(buf);
		}
	}

	do_zero(buf) {
		const pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.zero_layout],
			}),
			compute: {
				module: this.zero,
				entryPoint: "main",
			},
		});

		const group = this.device.createBindGroup({
			layout: this.zero_layout,
			entries: [
				{ binding: 0, resource: { buffer: buf.handle } },
			]
		});

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, group);
		pass.dispatchWorkgroups(Math.ceil(buf.work_size() / 64));
		pass.end();
		this.device.queue.submit([cmd.finish()]);
	}

	do_add_assign(buf, add) {
		const pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.add_assign_layout],
			}),
			compute: {
				module: this.add_assign,
				entryPoint: "main",
			},
		});

		const group = this.device.createBindGroup({
			layout: this.add_assign_layout,
			entries: [
				{ binding: 0, resource: { buffer: buf.handle } },
				{ binding: 1, resource: { buffer: add.handle } },
			]
		});

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, group);
		pass.dispatchWorkgroups(Math.ceil(buf.work_size() / 64));
		pass.end();
		this.device.queue.submit([cmd.finish()]);
	}

	do_zero(buf) {
		const pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.zero_layout],
			}),
			compute: {
				module: this.zero,
				entryPoint: "main",
			},
		});

		const group = this.device.createBindGroup({
			layout: this.zero_layout,
			entries: [
				{ binding: 0, resource: { buffer: buf.handle } },
			]
		});

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, group);
		pass.dispatchWorkgroups(Math.ceil(buf.work_size() / 64));
		pass.end();
		this.device.queue.submit([cmd.finish()]);
	}

	do_clear(img_buf) {
		const pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.clear_layout],
			}),
			compute: {
				module: this.clear,
				entryPoint: "main",
			},
		});

		const group = this.device.createBindGroup({
			layout: this.clear_layout,
			entries: [
				{ binding: 0, resource: { buffer: img_buf.img_buf } },
			]
		});

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, group);
		pass.dispatchWorkgroups(Math.ceil(img_buf.work_size() / 64));
		pass.end();
		this.device.queue.submit([cmd.finish()]);
	}

	do_split(img_buf, r_buf, g_buf, b_buf) {
		const pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.split_layout],
			}),
			compute: {
				module: this.split,
				entryPoint: "main",
			},
		});

		const group = this.device.createBindGroup({
			layout: this.split_layout,
			entries: [
				{ binding: 0, resource: { buffer: img_buf.img_buf } },
				{ binding: 1, resource: { buffer: r_buf.handle } },
				{ binding: 2, resource: { buffer: g_buf.handle } },
				{ binding: 3, resource: { buffer: b_buf.handle } },
			]
		});

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, group);
		pass.dispatchWorkgroups(Math.ceil(img_buf.work_size() / 64));
		pass.end();
		this.device.queue.submit([cmd.finish()]);
	}

	static channel_to_offset = new Map([["R", 0], ["G", 8], ["B", 16]]);
	static channel_to_mask = new Map([["R", 0xFF], ["G", 0xFF00], ["B", 0xFF0000]]);
	do_merge(img_buf, buf, channel) {
		const pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.merge_layout],
			}),
			compute: {
				module: this.merge,
				entryPoint: "main",
				constants: {
					BIT_OFFSET: Evaluator.channel_to_offset.get(channel),
					BIT_MASK: Evaluator.channel_to_mask.get(channel),
				},
			},
		});

		const group = this.device.createBindGroup({
			layout: this.merge_layout,
			entries: [
				{ binding: 0, resource: { buffer: img_buf.img_buf } },
				{ binding: 1, resource: { buffer: buf.handle } },
			]
		});

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, group);
		pass.dispatchWorkgroups(Math.ceil(img_buf.work_size() / 64));
		pass.end();
		this.device.queue.submit([cmd.finish()]);
	}

	do_conv2d(input, kernel, output) {
		const pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.conv2d_layout],
			}),
			compute: {
				module: this.conv2d,
				entryPoint: "main",
			},
		});

		const group = this.device.createBindGroup({
			layout: this.conv2d_layout,
			entries: [
				{ binding: 0, resource: { buffer: input.handle } },
				{ binding: 1, resource: { buffer: kernel.handle } },
				{ binding: 2, resource: { buffer: output.handle } },
				{ binding: 3, resource: { buffer: this.conv2d_cfg } },
			]
		});

		const cfg = new Uint32Array([
			input.width,
			input.height,
			kernel.width,
			kernel.height,
		]);
		this.device.queue.writeBuffer(this.conv2d_cfg, 0, cfg);

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(pipeline);
		pass.setBindGroup(0, group);
		pass.dispatchWorkgroups(Math.ceil(output.work_size() / 64));
		pass.end();
		this.device.queue.submit([cmd.finish()]);
	}

	async do_read_img(img_buf) {
		const cmd = this.device.createCommandEncoder();
		cmd.copyBufferToBuffer(img_buf.img_buf, img_buf.staging_out, img_buf.bytes_size());
		this.device.queue.submit([cmd.finish()]);
		await img_buf.staging_out.mapAsync(GPUMapMode.READ, 0, img_buf.bytes_size());
		const res = new Uint8Array(img_buf
			.staging_out
			.getMappedRange(0, img_buf.bytes_size())
			.slice(0)
		);
		img_buf.staging_out.unmap();
		return res;
	}

	async do_write_img(img_buf, img_rgba) {
		this.device.queue.writeBuffer(img_buf.img_buf, 0, img_rgba);
	}

	async do_write_data(data_buf, data) {
		this.device.queue.writeBuffer(data_buf.handle, 0, data);
	}

	static add_assign_kernel = `
@group(0) @binding(0)
var <storage, read_write> a: array<f32>;
@group(0) @binding(1)
var <storage, read> b: array<f32>;
override WRK_SIZE = 64;
@compute @workgroup_size(WRK_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
	a[id.x] += b[id.x];
}`;
	static zero_kernel = `
@group(0) @binding(0)
var <storage, read_write> a: array<f32>;
override WRK_SIZE = 64;
@compute @workgroup_size(WRK_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
	a[id.x] = 0.0;
}`;

	static clear_kernel = `
@group(0) @binding(0)
var<storage, read_write> image: array<u32>;
override WRK_SIZE = 64;
@compute @workgroup_size(WRK_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
	image[id.x] = 0xFF000000;
}`;

	static split_kernel = `
@group(0) @binding(0)
var<storage, read> image: array<u32>;
@group(0) @binding(1)
var<storage, read_write> r_channel: array<f32>;
@group(0) @binding(2)
var<storage, read_write> g_channel: array<f32>;
@group(0) @binding(3)
var<storage, read_write> b_channel: array<f32>;

override WRK_SIZE = 64;
@compute @workgroup_size(WRK_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
	r_channel[id.x] = f32((image[id.x] & 0x000000FF) >> 0) / 255;
	g_channel[id.x] = f32((image[id.x] & 0x0000FF00) >> 8) / 255;
	b_channel[id.x] = f32((image[id.x] & 0x00FF0000) >> 16) / 255;
}
`;

	static merge_kernel = `
@group(0) @binding(0)
var<storage, read_write> image: array<u32>;
@group(0) @binding(1)
var<storage, read> data: array<f32>;

override BIT_OFFSET: u32 = 0;
override BIT_MASK: u32 = 0;
override WRK_SIZE = 64;
@compute @workgroup_size(WRK_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
	var prev = f32((image[id.x] & BIT_MASK) >> BIT_OFFSET) / 255.0;
	var color = u32(clamp(prev + data[id.x], 0.0, 1.0) * 255.0);
	image[id.x] &= ~BIT_MASK;
	image[id.x] |= color << BIT_OFFSET;
}
`;

	static conv2d_kernel = `
@group(0) @binding(0)
var<storage, read> input: array<f32>;
@group(0) @binding(1)
var<storage, read> kernel: array<f32>;
@group(0) @binding(2)
var<storage, read_write> output: array<f32>;

struct Config {
	input_w: u32,
	input_h: u32,
	kernel_w: u32,
	kernel_h: u32,
}
@group(0) @binding(3)
var<uniform> cfg: Config;

override WRK_SIZE = 64;
@compute @workgroup_size(WRK_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
	var output_w = cfg.input_w - 2 * (cfg.kernel_w / 2);
	var output_h = cfg.input_h - 2 * (cfg.kernel_h / 2);
	var x = id.x % output_w;
	var y = id.x / output_w;
	if (y >= output_h) {
		return;
	}
	
	var sum: f32 = 0.0;
	for (var j: u32 = 0; j < cfg.kernel_h; j++) {
		for (var i: u32 = 0; i < cfg.kernel_w; i++) {
			var a = input[(y + j) * cfg.input_w + (x + i)];
			var b = kernel[j * cfg.kernel_w + i];
			sum += a * b;
		}
	}

	output[id.x] = sum;
}
`;
}

class Port {
	constructor(node, channel, kind) {
		this.node = node;
		this.channel = channel;
		this.kind = kind;
	}

	button() {
		const id = `port_${this.node.index}_${this.channel}_${this.kind}`;
		return document.getElementById(id);
	}
}

class Edge {
	static counter = 0;
	constructor(input, output) {
		Edge.counter += 1;
		this.index = Edge.counter;
		this.input = input;
		this.output = output;
	}

	render() {
		console.log(`Edge.render(${this.index})`);
		const edges = document.getElementById("edges_svg");
		const container = edges.getBoundingClientRect();
		const src = this.input.button().getBoundingClientRect();
		const dst = this.output.button().getBoundingClientRect();

		const x1 = src.left + src.width / 2 - container.left;
		const y1 = src.top + src.height / 2 - container.top;
		const x2 = dst.left + dst.width / 2 - container.left;
		const y2 = dst.top + dst.height / 2 - container.top;

		this.edge = document.createElementNS("http://www.w3.org/2000/svg", "line");
		this.edge.id = `edge_${this.index}`
		this.edge.setAttribute("x1", x1);
		this.edge.setAttribute("y1", y1);
		this.edge.setAttribute("x2", x2);
		this.edge.setAttribute("y2", y2);
		this.edge.setAttribute("stroke", "black");
		this.edge.setAttribute("stroke-width", "2");

		this.hitbox = document.createElementNS("http://www.w3.org/2000/svg", "line");
		this.hitbox.setAttribute("x1", x1);
		this.hitbox.setAttribute("y1", y1);
		this.hitbox.setAttribute("x2", x2);
		this.hitbox.setAttribute("y2", y2);
		this.hitbox.setAttribute("stroke-width", "5");
		this.hitbox.setAttribute("stroke", "red");
		this.hitbox.setAttribute("stroke-opacity", "0%");
		let is_mouseover = false;
		this.hitbox.addEventListener("mouseover", () => {
			this.hitbox.setAttribute("stroke-opacity", "100%");
			this.input.button().className = "selected_port";
			this.output.button().className = "selected_port";
			is_mouseover = true;
		});
		this.hitbox.addEventListener("mouseleave", () => {
			is_mouseover = false;
			this.hitbox.setAttribute("stroke-opacity", "0%");
			this.input.button().removeAttribute("class");
			this.output.button().removeAttribute("class");
		})
		this.hitbox.addEventListener("click", () => {
			if (is_mouseover) {
				this.remove();
				is_mouseover = false;
				this.input.button().removeAttribute("class");
				this.output.button().removeAttribute("class");
			}
		});

		edges.appendChild(this.edge);
		edges.appendChild(this.hitbox);
	}

	redraw() {
		this.edge.remove();
		this.hitbox.remove();
		this.render();
	}

	remove() {
		if (this.edge) this.edge.remove();
		if (this.hitbox) this.hitbox.remove();
		this.input.node.outs.get(this.input.channel).delete(this);
		this.output.node.ins.get(this.output.channel).delete(this);
	}
}

class Node {
	static counter = 0;
	static all_nodes = new Set();
	static current_selected_port = null;
	static evaluator = new Evaluator();

	constructor(impl) {
		Node.counter += 1;
		this.index = Node.counter;
		this.impl = impl;
		this.ins = new Map();
		this.outs = new Map();
		this.x = 0;
		this.y = 0;
		this.impl.set_parent(this);
		for (const channel of this.impl.in_port_names) {
			this.ins.set(channel, new Set());
		}
		for (const channel of this.impl.out_port_names) {
			this.outs.set(channel, new Set());
		}

		Node.all_nodes.add(this);

		this.div = document.createElement("div");
		this.div.className = "graph_node";
		this.div.style = `top: ${this.y}; left: ${this.x};`;
		let delta = { x: 0, y: 0 };
		this.div.addEventListener("dragstart", (event) => {
			delta.x = this.x - event.x;
			delta.y = this.y - event.y;
			event.dataTransfer.effectAllowed = "move";
		});
		this.div.draggable = true;
		this.div.addEventListener("dragend", (event) => {
			this.move_to(event.x + delta.x, event.y + delta.y);
		});

		this.content = document.createElement("div");
		this.content.className = "node_content";


		this.div.appendChild(this.init_header());
		this.div.appendChild(this.content);
		this.div.appendChild(this.init_footer());

		const graph_div = document.getElementById("graph_div");
		graph_div.appendChild(this.div);
		this.render();
	}

	init_footer() {
		const footer = document.createElement("div");
		footer.className = "node_footer";
		const left_group = document.createElement("div");
		left_group.className = "node_footer_left";
		const right_group = document.createElement("div");
		right_group.className = "node_footer_right";
		footer.appendChild(left_group);
		footer.appendChild(right_group);

		right_group.appendChild(this.init_port_group("out", this.impl.out_port_names));
		this.size_text = document.createElement("span");
		this.size_text.textContent = "Size: ? x ?";
		left_group.appendChild(this.size_text);

		return footer;
	}

	on_size_update() {
		const size = this.impl.compute_image_size();
		console.log(`on_size_update(${this.index})`, size);
		if (size.known) {
			this.size_text.textContent = `Size: ${size.w} x ${size.h}`;
			for (const port of this.outs.values()) {
				for (const edge of port) {
					if (!edge.output.node.impl.verify_io()) {
						edge.remove();
					}
					edge.output.node.on_size_update();
				}
			}
		} else {
			this.size_text.textContent = "Size: ? x ?";
		}
	}

	init_header() {
		const header = document.createElement("div");
		header.className = "node_header";
		const left_group = document.createElement("div");
		left_group.className = "node_header_left";
		const right_group = document.createElement("div");
		right_group.className = "node_header_right";
		header.appendChild(left_group);
		header.appendChild(right_group);

		left_group.appendChild(this.init_port_group("in", this.impl.in_port_names));
		const label = document.createElement("span");
		label.textContent = `Node ${this.index}`;
		left_group.appendChild(label);

		const remove = document.createElement("button");
		remove.textContent = "x";
		remove.addEventListener("click", () => {
			for (const port of this.ins.values()) {
				for (const edge of port) edge.remove();
			}
			for (const port of this.outs.values()) {
				for (const edge of port) edge.remove();
			}
			this.div.remove();
			if (this.impl.on_remove) this.impl.on_remove();
			Node.all_nodes.delete(this);
		});

		const hide = document.createElement("button");
		let hidden = false;
		hide.textContent = "^";
		hide.addEventListener("click", () => {
			if (hidden) {
				hide.textContent = "^";
				hidden = false;
				this.content.removeAttribute("style");
				this.on_div_updated();
			} else {
				hide.textContent = "v";
				this.content.style = "display: none;";
				hidden = true;
				this.on_div_updated();
			}
		});

		const rerun = document.createElement("button");
		rerun.textContent = "⟳";
		rerun.addEventListener("click", () => {
			this.evaluate_starting_from_here();
		});

		right_group.appendChild(remove);
		right_group.appendChild(hide);
		right_group.appendChild(rerun);

		return header;
	}

	init_port_group(kind, names) {
		const ports_div = document.createElement("div");
		for (const name of names) {
			const button = document.createElement("button");
			button.id = `port_${this.index}_${name}_${kind}`;
			const info = new Port(this, name, kind);

			button.addEventListener("click", () => {
				const other = Node.current_selected_port;
				if (Node.current_selected_port === null) {
					Node.current_selected_port = info;
					info.button().className = "selected_port";
				} else if (Node.current_selected_port.node === info.node) {
					other.button().removeAttribute("class");
					Node.current_selected_port = null;
				} else if (Node.current_selected_port.kind !== info.kind) {
					other.button().removeAttribute("class");
					Node.current_selected_port = null;
					if (info.kind == "in") {
						Node.connect(other, info);
					} else {
						Node.connect(info, other);
					}
					other.button().removeAttribute("class");
				} else {
					// dont connect 
				}
			});
			button.textContent = name;
			ports_div.appendChild(button);
		}
		return ports_div;
	}

	static reachable(node) {
		const stack = [];
		const visited = new Set();
		stack.push(node);
		visited.add(node);

		while (stack.length > 0) {
			const cur = stack.pop();
			for (const port of cur.outs.values()) {
				for (const edge of port) {
					const next = edge.output.node;
					if (!visited.has(next)) {
						visited.add(next);
						stack.push(next);
					}
				}
			}
		}

		return visited;
	}

	static connect(input, output) {
		console.log(`Connecting ${input.node.index}@${input.channel} -> ${output.node.index}@${output.channel}`);
		if (Node.reachable(output.node).has(input.node)) {
			console.warn("Loop detected");
			return;
		}

		const edge = new Edge(input, output);

		input.node.outs.get(input.channel).add(edge);
		output.node.ins.get(output.channel).add(edge);

		if (!input.node.impl.verify_io() || !output.node.impl.verify_io()) {
			edge.remove();
		} else {
			edge.render();
		}
		output.node.on_size_update();
	}

	render() {
		this.div.style = `top: ${this.y}; left: ${this.x};`;
		this.impl.render(this.content);
	}

	move_to(x, y) {
		this.x = x;
		this.y = y;
		this.on_div_updated();
	}

	on_div_updated() {
		this.render();
		for (const port of this.ins.values()) {
			for (const edge of port) {
				edge.redraw();
			}
		}
		for (const port of this.outs.values()) {
			for (const edge of port) {
				edge.redraw();
			}
		}
	}

	async on_update() { }

	get_output(channel) {
		return this.impl.get_output(channel);
	}

	async evaluate_starting_from_here() {
		console.log(`evaluate_starting_from_here(${this.index})`);
		const work_list = [this];
		const waiting = new Set([this]);
		const order = [];

		while (work_list.length > 0) {
			const cur = work_list.shift();
			let ok = true;
			for (const port of cur.ins.values()) {
				for (const edge of port) {
					const prev = edge.input.node;
					if (waiting.has(prev)) {
						ok = false;
						break;
					}
				}
				if (!ok) break;
			}

			if (ok) {
				const res = await cur.impl.evaluate();
				console.log(`eval(${cur.index}):`, res);

				waiting.delete(cur);
				if (res === "continue") {
					order.push(cur);
					for (const port of cur.outs.values()) {
						for (const edge of port) {
							const next = edge.output.node;
							work_list.push(next);
							waiting.add(next);
						}
					}
				}
			} else {
				work_list.push(cur);
			}
		}

		for (const node of order) {
			await node.impl.eval_cleanup();
		}
	}
}

class ImageSrcNode {
	static counter = 0;

	constructor() {
		ImageSrcNode.counter += 1;
		this.index = ImageSrcNode.counter;
		this.in_port_names = [];
		this.out_port_names = ["R", "G", "B"];
		this.node = null;
		this.parent_div = null;
		this.size = { w: 0, h: 0, known: false };
	}
	set_parent(node) {
		this.node = node;
	}
	verify_io() {
		return true;
	}

	get_output(channel) {
		switch (channel) {
			case "R": return this.run.r_buf;
			case "G": return this.run.g_buf;
			case "B": return this.run.b_buf;
		}
	}

	async evaluate() {
		if (!this.size.known) {
			return "stop";
		}

		if (this.run) {
			Node.evaluator.give_up_buffer(this.run.img_buf);
			Node.evaluator.give_up_buffer(this.run.r_buf);
			Node.evaluator.give_up_buffer(this.run.g_buf);
			Node.evaluator.give_up_buffer(this.run.b_buf);
		}
		this.run = {
			img_buf: Node.evaluator.request_img_buffer(this.size.w, this.size.h),
			r_buf: Node.evaluator.request_data_buffer(this.size.w, this.size.h),
			g_buf: Node.evaluator.request_data_buffer(this.size.w, this.size.h),
			b_buf: Node.evaluator.request_data_buffer(this.size.w, this.size.h),
		};
		const ctx = this.canvas.getContext("2d");
		const img_data = ctx.getImageData(0, 0, this.size.w, this.size.h);
		await Node.evaluator.do_write_img(this.run.img_buf, img_data.data);
		Node.evaluator.do_split(this.run.img_buf, this.run.r_buf, this.run.g_buf, this.run.b_buf);

		return "continue";
	}

	async eval_cleanup() { }

	render(parent_div) {
		if (this.parent_div === null) {
			this.parent_div = parent_div;
			const label = document.createElement("label");
			const input = document.createElement("input");
			this.canvas = document.createElement("canvas");
			this.canvas.className = "image_view_canvas";
			const ctx = this.canvas.getContext("2d");
			input.type = "file";
			input.name = `image_src_${this.index}`;
			input.accept = "image/*";
			label.htmlFor = input.name;
			input.addEventListener("change", () => {
				const file = input.files[0];
				const img = document.createElement("img");
				img.src = URL.createObjectURL(file);
				img.addEventListener("load", () => {
					this.canvas.width = img.width;
					this.canvas.height = img.height;
					ctx.drawImage(
						img,
						0, 0, img.width, img.height,
					);
					this.size = { w: img.width, h: img.height, known: true };
					this.node.on_div_updated();
					this.node.on_size_update();

					this.node.evaluate_starting_from_here();
				});
			});
			this.div = document.createElement("div");
			this.div.className = "image_src_content";
			this.div.appendChild(label);
			this.div.appendChild(input);
			this.div.appendChild(document.createElement("br"));
			this.div.appendChild(this.canvas);

			this.parent_div = parent_div;
			this.parent_div.appendChild(this.div);
		}
	}

	compute_image_size() {
		return this.size;
	}
}

class ConvFilterNode {
	static counter = 0;

	constructor(w, h, matrix) {
		ConvFilterNode.counter += 1;

		this.index = ConvFilterNode.counter;
		this.in_port_names = ["o"];
		this.out_port_names = ["o"];
		this.parent_div = null;
		this.node = null;

		this.matrix = matrix || new Float32Array(3 * 3);
		this.w = w || 3;
		this.h = h || 3;
	}

	set_parent(node) {
		this.node = node;
	}
	verify_io() {
		for (const port of this.node.ins.values()) {
			if (port.size > 1) {
				console.warn("ConvFilter nodes only take 1 input");
				return false;
			}
		}
		return true;
	}

	async evaluate() {
		const size = this.compute_image_size();
		if (!size.known) {
			return "stop";
		}
		if (this.run) {
			Node.evaluator.give_up_buffer(this.run.output);
			Node.evaluator.give_up_buffer(this.run.kernel);
		}
		this.run = {
			output: Node.evaluator.request_data_buffer(size.w, size.h),
			kernel: Node.evaluator.request_data_buffer(this.w, this.h),
		};
		await Node.evaluator.do_write_data(this.run.kernel, this.matrix);
		const input = this.node.ins.get("o").values().next().value.input;
		const input_buf = input.node.get_output(input.channel);
		Node.evaluator.do_conv2d(input_buf, this.run.kernel, this.run.output);

		return "continue"
	}

	eval_cleanup() { }

	get_output() {
		return this.run.output;
	}

	compute_image_size() {
		const edge = this.node.ins.get("o").values().next().value;
		if (edge === undefined) {
			return { w: 0, h: 0, known: false };
		}
		const in_size = edge.input.node.impl.compute_image_size();
		if (!in_size.known) {
			return { w: 0, h: 0, known: false };
		}
		return {
			known: true,
			w: in_size.w - 2 * Math.floor(this.w / 2),
			h: in_size.h - 2 * Math.floor(this.h / 2),
		};
	}

	render(parent_div) {
		if (this.parent_div === null) {
			this.div = document.createElement("div");
			const config_div = document.createElement("div");
			config_div.className = "conv_config";

			const label = document.createElement("label");
			label.textContent = "Size:";
			config_div.appendChild(label);
			const inputs = []
			const dim_count = 2;
			const dims = [this.w, this.h];
			for (let i = 0; i < dim_count; i++) {
				const input = document.createElement("input");
				input.type = "number";
				config_div.appendChild(input);
				input.value = `${dims[i]}`;
				input.addEventListener("change", () => {
					const width = +inputs[0].value;
					const height = +inputs[1].value;
					this.matrix = new Float32Array(width * height);
					this.resize_matrix(width, height);
					this.node.on_div_updated();
				});

				if (i + 1 !== dim_count) {
					const x = document.createElement("span");
					x.textContent = "x";
					config_div.appendChild(x);
				}
				inputs.push(input);
			}

			this.matrix_div = document.createElement("div");
			this.matrix_div.className = "conv_matrix";
			this.div.appendChild(config_div);
			this.div.appendChild(this.matrix_div);
			this.parent_div = parent_div;
			this.parent_div.appendChild(this.div);
			this.resize_matrix(this.w, this.h);
		}
	}

	set_matrix_element(i, j, x) {
		this.matrix[j * this.w + i] = x;
	}

	resize_matrix(w, h) {
		this.w = w;
		this.h = h;
		this.node.on_size_update();

		console.log(`redraw_matrix(${w}, ${h})`);
		while (this.matrix_div.firstChild) this.matrix_div.firstChild.remove();

		const table = document.createElement("table");
		for (let j = 0; j < h; j++) {
			const row = document.createElement("tr");
			table.appendChild(row);
			for (let i = 0; i < w; i++) {
				const data = document.createElement("td");
				row.appendChild(data);
				const input = document.createElement("input");
				input.className = "matrix_entry";
				input.type = "number";
				input.value = this.matrix[j * w + i];
				input.addEventListener("change", () => {
					this.set_matrix_element(i, j, +input.value);
				});
				data.appendChild(input);
			}
		}
		this.matrix_div.appendChild(table);
	}
}

class ImageViewNode {
	constructor() {
		this.in_port_names = ["R", "G", "B"];
		this.out_port_names = [];
		this.node = null;
	}

	set_parent(node) {
		this.node = node;
	}

	verify_io() {
		const common_size = this.compute_image_size();
		for (const port of this.node.ins.values()) {
			for (const edge of port) {
				if (!common_size.known) {
					continue;
				}

				const in_size = edge.input.node.impl.compute_image_size();
				if (in_size.known && (common_size.w != in_size.w || common_size.h != in_size.h)) {
					console.warn("ImageView input sizes should all be the same");
					return false;
				}
			}
		}
		return true;
	}
	compute_image_size() {
		for (const port of this.node.ins.values()) {
			for (const edge of port) {
				const in_size = edge.input.node.impl.compute_image_size();
				if (in_size.known) {
					return in_size;
				}
			}
		}
		return { w: 0, h: 0, known: false };
	}

	render(parent_div) {
		if (!this.parent_div) {
			this.canvas = document.createElement("canvas");
			this.canvas.className = "image_view_canvas";
			this.parent_div = parent_div;
			parent_div.appendChild(this.canvas);
		}
	}

	async evaluate() {
		const size = this.compute_image_size();
		if (!size.known || this.run) {
			return "stop";
		}

		this.run = { img_buf: Node.evaluator.request_img_buffer(size.w, size.h) };
		Node.evaluator.do_clear(this.run.img_buf);
		for (const port of this.node.ins.values()) {
			for (const edge of port) {
				const buf = edge.input.node.get_output(edge.input.channel);
				console.assert(buf.width == size.w && buf.height == size.h);
				Node.evaluator.do_merge(this.run.img_buf, buf, edge.output.channel);
			}
		}

		const rgba = await Node.evaluator.do_read_img(this.run.img_buf);
		console.log(rgba);
		const ctx = this.canvas.getContext("2d");
		this.canvas.width = size.w;
		this.canvas.height = size.h;
		const img_data = ctx.createImageData(size.w, size.h);
		for (let i = 0; i < rgba.length; i += 4) {
			img_data.data[i + 0] = rgba[i + 0];
			img_data.data[i + 1] = rgba[i + 1];
			img_data.data[i + 2] = rgba[i + 2];
			img_data.data[i + 3] = rgba[i + 3];
		}
		ctx.putImageData(img_data, 0, 0);

		return "continue";
	}

	async eval_cleanup() {
		Node.evaluator.give_up_buffer(this.run.img_buf);
		this.run = undefined;
	}
}

class AddNode {
	constructor() {
		this.in_port_names = ["o"];
		this.out_port_names = ["o"];
		this.node = null;
	}

	set_parent(node) {
		this.node = node;
	}

	verify_io() {
		const size = this.compute_image_size();
		if (!size.known) return true;
		for (const port of this.node.ins.values()) {
			for (const edge of port) {
				const in_size = edge.input.node.impl.compute_image_size();
				if (in_size.known && (in_size.w !== size.w || in_size.h !== size.h)) {
					return false;
				}
			}
		}
		return true;
	}

	compute_image_size() {
		for (const port of this.node.ins.values()) {
			for (const edge of port) {
				const in_size = edge.input.node.impl.compute_image_size();
				if (in_size.known) {
					return in_size;
				}
			}
		}
		return { w: 0, h: 0, known: false };
	}

	render(parent_div) {
		if (!this.parent_div) {
			const p = document.createElement("h2");
			p.textContent = "+";
			this.parent_div = parent_div;
			parent_div.appendChild(p);
		}
	}

	async evaluate() {
		const size = this.compute_image_size();
		if (!size.known) {
			return "stop";
		}

		if (this.run) {
			Node.evaluator.give_up_buffer(this.run.buf);
		}

		this.run = { buf: Node.evaluator.request_data_buffer(size.w, size.h) };

		Node.evaluator.do_zero(this.run.buf);
		for (const port of this.node.ins.values()) {
			for (const edge of port) {
				const buf = edge.input.node.get_output(edge.input.channel);
				console.assert(buf.width == size.w && buf.height == size.h);
				Node.evaluator.do_add_assign(this.run.buf, buf, edge.output.channel);
			}
		}
		return "continue";
	}

	async eval_cleanup() { }

	get_output() {
		return this.run.buf;
	}
}

function gaussian_conv(r, sigma) {
	const n = r * 2 + 1;
	let mat = new Float32Array(n * n);
	const mul = 1.0 / (2.0 * Math.PI * sigma * sigma);
	for (let j = 0; j < n; j++) {
		for (let i = 0; i < n; i++) {
			let x = i - r;
			let y = j - r;
			const g = mul * Math.exp(-(x * x + y * y) / (2.0 * sigma * sigma));
			mat[j * n + i] = g;
		}
	}
	return new ConvFilterNode(n, n, mat);
}

function init() {
	for (const { id, init_fn } of [
		{ id: "new_img_source", init_fn: () => new ImageSrcNode() },
		{ id: "new_img_view", init_fn: () => new ImageViewNode() },
		{ id: "new_conv_filter", init_fn: () => new ConvFilterNode() },
		{ id: "new_add", init_fn: () => new AddNode() },
	]) {
		const b = document.getElementById(id);
		b.addEventListener("click", () => {
			const a = new Node(init_fn());
			a.move_to(0, window.scrollY);
		});
	}

	const source = new Node(new ImageSrcNode());
	const grayscale = new Node(new AddNode());
	const grayscale_view = new Node(new ImageViewNode());
	const blur = new Node(gaussian_conv(3, 3, 10));
	const blur_view = new Node(new ImageViewNode());
	source.move_to(100, 100);
	grayscale.move_to(100, 800);
	grayscale_view.move_to(500, 800);
	blur.move_to(100, 1200);
	blur_view.move_to(500, 1200);
	Node.connect(new Port(grayscale, "o", "out"), new Port(blur, "o", "in"));

	let x = 100;
	for (const dim of ["R", "G", "B"]) {
		const ch = new Node(new ConvFilterNode(1, 1, new Float32Array([1 / 3])));
		ch.move_to(x, 500);
		x += 300;
		Node.connect(new Port(source, dim, "out"), new Port(ch, "o", "in"));
		Node.connect(new Port(ch, "o", "out"), new Port(grayscale, "o", "in"));
		Node.connect(new Port(grayscale, "o", "out"), new Port(grayscale_view, dim, "in"));
		Node.connect(new Port(blur, "o", "out"), new Port(blur_view, dim, "in"));
	}
}

