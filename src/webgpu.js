
let webgpu_net = null;
async function init_webgpu() {
	if (!navigator.gpu) {
		console.log("WebGPU not supported");
		return;
	}
	const adapter = await navigator.gpu.requestAdapter();
	if (!adapter) {
		console.log("Could not request webgpu adapter");
		return;
	}
	const device = await adapter.requestDevice();
	webgpu_net = new Network(device, 28, 28, 1);
	webgpu_net.conv(3, 3, 1, new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 0]), "id");
	webgpu_net.conv(3, 3, 1, new Float32Array([0, 0, 0, 0, 1, 0, 0, 0, 0]), "id2");
	// webgpu_net.conv(3, 3, 1, new Float32Array([0, 1 / 4, 0, 1 / 4, 0, 1 / 4, 0, 1 / 4, 0]), "avg");
	webgpu_net.finish();
}

class Network {
	constructor(device, w, h, ch) {
		this.device = device;
		this.shader = device.createShaderModule({
			code: Network.conv_shader,
		});
		this.eval_pipeline = device.createComputePipeline({
			layout: "auto",
			compute: {
				module: this.shader,
				entryPoint: "eval_main",
			},
		});
		this.work_bufs = [null, null];
		this.staging_in = null;
		this.staging_out = null;
		this.stages = [{
			w, h, ch, kind: "input",
			size: { w, h, ch },
			byte_size: this.buf_size_to_bytes({ w, h, ch }),
		}];
		this.cfg_buf = this.device.createBuffer({
			label: "u_cfg_buf",
			size: 8 * 4,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
		this.debugxyz = null;
		this.debugxyz_staging = null;
	}

	// data is an Float32Array packed in order [y, x, ch]
	conv(w, h, ch_out, data, name) {
		if (w % 2 != 1 || h % 2 != 1) {
			throw new Error("Only support odd-sized convolution filters");
		}
		const idx = this.stages.length;
		const filter = this.device.createBuffer({
			label: name,
			size: w * h * ch_out * this.stages[idx - 1].ch * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		const size = this.size_after_conv(this.stages[idx - 1].size, { w, h, ch: ch_out });
		const byte_size = this.buf_size_to_bytes(size);
		this.stages.push({
			w, h, ch: ch_out,
			kind: "conv",
			filter,
			bind_group: null,
			size,
			byte_size
		});
		this.device.queue.writeBuffer(filter, 0, data);
	}

	size_after_conv(buf_size, conv_stage) {
		return {
			w: buf_size.w - 2 * Math.floor(conv_stage.w / 2),
			h: buf_size.h - 2 * Math.floor(conv_stage.h / 2),
			ch: conv_stage.ch,
		};
	}
	buf_size_to_bytes(buf_size) {
		return buf_size.w * buf_size.h * buf_size.ch * 4;
	}

	finish() {
		let max_size = 0;
		let max_debug = 0;
		for (const x of this.stages) {
			max_size = Math.max(max_size, x.byte_size);
			max_debug = Math.max(max_debug, x.size.w * x.size.h * x.size.ch);
		}

		this.debugxyz = this.device.createBuffer({
			label: "debugxyz",
			size: max_debug * 12,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
		});
		this.debugxyz_staging = this.device.createBuffer({
			label: "debugxyz_staging",
			size: max_debug * 12,
			usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
		})

		this.work_bufs[0] = this.device.createBuffer({
			label: "work_0",
			size: max_size,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
		});
		this.work_bufs[1] = this.device.createBuffer({
			label: "work_1",
			size: max_size,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_SRC,
		});
		this.staging_in = this.device.createBuffer({
			label: "staging_in",
			size: max_size,
			usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
		});
		this.staging_out = this.device.createBuffer({
			label: "staging_out",
			size: max_size,
			usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
		});

		for (let i = 1; i < this.stages.length; i++) {
			const this_stage = this.stages[i];
			this_stage.bind_group = this.device.createBindGroup({
				layout: this.eval_pipeline.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: this.work_bufs[(i - 1) % 2] } },
					{ binding: 1, resource: { buffer: this_stage.filter } },
					{ binding: 2, resource: { buffer: this.work_bufs[i % 2] } },
					{ binding: 3, resource: { buffer: this.cfg_buf } },
					{ binding: 4, resource: { buffer: this.debugxyz } },
				],
			});
		}
	}

	async eval(input_data) {
		if (input_data.byteLength != this.stages[0].byte_size) {
			throw new Error("input buf size mismatch");
		}
		await this.staging_in.mapAsync(GPUMapMode.WRITE);
		new Float32Array(this.staging_in.getMappedRange()).set(input_data);
		this.staging_in.unmap();

		const cmd = this.device.createCommandEncoder();
		const pass = cmd.beginComputePass();
		pass.setPipeline(this.eval_pipeline);
		cmd.copyBufferToBuffer(this.staging_in, this.work_bufs[0], this.stages[0].byte_size);

		for (let i = 1; i < this.stages.length; i++) {
			const stage = this.stages[i];
			const prev_stage = this.stages[i - 1];
			const cfg_data = new Uint32Array([
				prev_stage.size.w,
				prev_stage.size.h,
				prev_stage.size.ch,
				stage.w,
				stage.h,
				stage.ch,
				0, 0
			]);
			this.device.queue.writeBuffer(this.cfg_buf, 0, cfg_data);

			pass.setBindGroup(0, stage.bind_group);
			pass.dispatchWorkgroups(Math.ceil(stage.size.w * stage.size.h * stage.size.ch / 64));

			console.log(`Stage ${i}: ${prev_stage.size.w}x${prev_stage.size.h}x${prev_stage.size.ch}@${(i - 1) % 2} -> ${stage.size.w}x${stage.size.h}x${stage.size.ch}@${i % 2}`);
		}

		const last_stage = this.stages[this.stages.length - 1];
		console.log(`Result: ${last_stage.size.w}x${last_stage.size.h}x${last_stage.size.ch}@${(this.stages.length - 1) % 2}`);
		pass.end();
		cmd.copyBufferToBuffer(
			this.work_bufs[(this.stages.length - 1) % 2],
			this.staging_out,
			last_stage.byte_size,
		);

		const debug_size = last_stage.size.w * last_stage.size.h * last_stage.size.ch * 12;
		cmd.copyBufferToBuffer(this.debugxyz, this.debugxyz_staging, debug_size);

		this.device.queue.submit([cmd.finish()]);

		await this.staging_out.mapAsync(GPUMapMode.READ, 0, last_stage.byte_size);
		const res = new Float32Array(this.staging_out.getMappedRange(0, last_stage.byte_size).slice(0));

		await this.debugxyz_staging.mapAsync(GPUMapMode.READ);
		const debug = new Uint32Array(this.debugxyz_staging.getMappedRange().slice(0));
		console.log(debug);
		// for (let i = 0; i < debug.length; i += 3) {
		// 	if (debug[i + 0] == 9 && debug[i + 1] == 9) {
		// 		console.log(i, "(", debug[i + 0], debug[i + 1], debug[i + 2], ")");
		// 	}
		// }

		this.debugxyz_staging.unmap();
		this.staging_out.unmap();

		return { data: res, w: last_stage.size.w, h: last_stage.size.h };
	}

	static conv_shader = `
@group(0) @binding(0)
var<storage, read> input: array<f32>;
@group(0) @binding(1)
var<storage, read> conv_filter: array<f32>;
@group(0) @binding(2)
var<storage, read_write> output: array<f32>;

struct Config {
	input_width: u32,
	input_height: u32,
	input_channels: u32,
	filter_width: u32,
	filter_height: u32,
	out_channels: u32,
	padding: vec2<u32>,
}

@group(0) @binding(3)
var<uniform> cfg: Config;

@group(0) @binding(4)
var<storage, read_write> debugxyz: array<u32>;

fn to_coordinates(id: u32) -> vec3u {
	var out_width = cfg.input_width - (cfg.filter_width / 2) * 2;
	var z = id % cfg.out_channels;
	var x = (id / cfg.out_channels) % out_width;
	var y = (id / cfg.out_channels) / out_width;
	return vec3u(x, y, z);
}

fn apply(out_x: u32, out_y: u32, out_ch: u32) {
	var in_x = out_x;
	var in_y = out_y;

	var y_stride: u32 = cfg.input_width * cfg.input_channels;
	var x_stride: u32 = cfg.input_channels;
	var z_stride: u32 = 1;

	var l_stride: u32 = 1;
	var k_stride: u32 = cfg.out_channels;
	var i_stride: u32 = k_stride * cfg.input_channels;
	var j_stride: u32 = i_stride * cfg.filter_width;
	var out_width: u32 = cfg.input_width - (cfg.filter_width / 2) * 2;

	var sum: f32 = 0.0;
	for (var j: u32 = 0; j < cfg.filter_height; j++) {
		for (var i: u32 = 0; i < cfg.filter_width; i++) {
			for (var k: u32 = 0; k < cfg.input_channels; k++) {
				sum += input[(in_y + j) * y_stride + (in_x + i) * x_stride + k * z_stride] * 
					conv_filter[i * i_stride + j * j_stride + k * k_stride * out_ch * l_stride];
			}
		}
	}

	output[out_y * out_width * cfg.out_channels + out_x * cfg.out_channels + out_ch] = sum;
}

override wrk_size = 64;
@compute @workgroup_size(wrk_size)
fn eval_main(@builtin(global_invocation_id) id: vec3u) {
	var coords = to_coordinates(id.x);

	var out_height = cfg.input_height - (cfg.filter_height / 2) * 2;
	var out_width = cfg.input_width - (cfg.filter_width / 2) * 2;
	if (coords.y >= out_height) {
		return;
	}

	apply(coords.x, coords.y, coords.z);
	debugxyz[id.x * 3 + 0] = coords.x;
	debugxyz[id.x * 3 + 1] = coords.y;
	debugxyz[id.x * 3 + 2] = id.x;

	var idx = coords.y * out_width * cfg.out_channels + coords.x * cfg.out_channels + coords.z;
	if (coords.x == 9 && coords.y == 9) {
		output[idx] = 0.5;
	}
}
`
}
