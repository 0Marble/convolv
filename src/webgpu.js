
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
	webgpu_net.conv(3, 3, 2, new Float32Array([-1, -1, -1, 2, -1, -1, 2, -1, 2, 2, 2, -1, -1, -1, -1, 2, -1, -1]), "edges");
	webgpu_net.conv(1, 1, 1, new Float32Array([1, 1]), "add");

	webgpu_net.finish();
}

class Network {
	constructor(device, w, h, ch) {
		this.device = device;
		this.shader = device.createShaderModule({
			code: Network.conv_shader,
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
		this.bind_group_layout = this.device.createBindGroupLayout({
			entries: [
				{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
				{ binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
				{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
				{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
				{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
			],
		});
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
		for (const x of this.stages) {
			max_size = Math.max(max_size, x.byte_size);
		}

		this.debugxyz = this.device.createBuffer({
			label: "debugxyz",
			size: max_size * 3,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
		});
		this.debugxyz_staging = this.device.createBuffer({
			label: "debugxyz_staging",
			size: max_size * 3,
			usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
		})

		this.work_bufs[0] = this.device.createBuffer({
			label: "work_0",
			size: max_size * 3,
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
				layout: this.bind_group_layout,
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

	async eval(input_data, do_debug = false) {
		const eval_pipeline = this.device.createComputePipeline({
			layout: this.device.createPipelineLayout({
				bindGroupLayouts: [this.bind_group_layout],
			}),
			compute: {
				module: this.shader,
				entryPoint: "eval_main",
				constants: {
					DEBUG: do_debug,
				},
			},
		});
		if (input_data.byteLength != this.stages[0].byte_size) {
			throw new Error("input buf size mismatch");
		}
		await this.staging_in.mapAsync(GPUMapMode.WRITE);
		new Float32Array(this.staging_in.getMappedRange()).set(input_data);
		this.staging_in.unmap();


		const res = [];
		for (let i = 1; i < this.stages.length; i++) {
			const stage = this.stages[i];
			const prev_stage = this.stages[i - 1];
			console.log(`Stage ${i}: ${prev_stage.size.w}x${prev_stage.size.h}x${prev_stage.size.ch}@${(i - 1) % 2} -> ${stage.size.w}x${stage.size.h}x${stage.size.ch}@${i % 2}`);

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

			const cmd = this.device.createCommandEncoder();
			const pass = cmd.beginComputePass();
			pass.setPipeline(eval_pipeline);
			cmd.copyBufferToBuffer(this.staging_in, this.work_bufs[0], this.stages[0].byte_size);
			pass.setBindGroup(0, stage.bind_group);
			pass.dispatchWorkgroups(Math.ceil(stage.size.w * stage.size.h * stage.size.ch / 64));
			pass.end();

			cmd.copyBufferToBuffer(this.work_bufs[i % 2], this.staging_out, stage.byte_size);
			if (do_debug) {
				cmd.copyBufferToBuffer(this.debugxyz, this.debugxyz_staging, stage.byte_size * 3);
			}
			this.device.queue.submit([cmd.finish()]);

			if (do_debug) {
				await this.debugxyz_staging.mapAsync(GPUMapMode.READ);
				const debug = new Uint32Array(this.debugxyz_staging.getMappedRange().slice(0));
				console.log(debug);
				this.debugxyz_staging.unmap();
			}

			await this.staging_out.mapAsync(GPUMapMode.READ, 0, stage.byte_size);
			const frame = new Float32Array(this.staging_out.getMappedRange(0, stage.byte_size).slice(0));
			res.push({ frame, w: stage.size.w, h: stage.size.h, ch: stage.size.ch });
			this.staging_out.unmap();

		}

		return res;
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

	var l_stride: u32 = cfg.input_channels;
	var k_stride: u32 = 1;
	var i_stride: u32 = cfg.input_channels * cfg.out_channels;
	var j_stride: u32 = i_stride * cfg.filter_width;
	var out_width: u32 = cfg.input_width - (cfg.filter_width / 2) * 2;

	var sum: f32 = 0.0;
	for (var j: u32 = 0; j < cfg.filter_height; j++) {
		for (var i: u32 = 0; i < cfg.filter_width; i++) {
			for (var k: u32 = 0; k < cfg.input_channels; k++) {
				sum += input[(in_y + j) * y_stride + (in_x + i) * x_stride + k * z_stride] * 
					conv_filter[i * i_stride + j * j_stride + k * k_stride + out_ch * l_stride];
			}
		}
	}

	output[out_y * out_width * cfg.out_channels + out_x * cfg.out_channels + out_ch] = sum;
}

override DEBUG: bool = false;
@group(0) @binding(4)
var<storage, read_write> debugxyz: array<u32>;

override WRK_SIZE = 64;
@compute @workgroup_size(WRK_SIZE)
fn eval_main(@builtin(global_invocation_id) id: vec3u) {
	var coords = to_coordinates(id.x);

	var out_height = cfg.input_height - (cfg.filter_height / 2) * 2;
	var out_width = cfg.input_width - (cfg.filter_width / 2) * 2;
	if (coords.y >= out_height) {
		return;
	}

	apply(coords.x, coords.y, coords.z);
	if (DEBUG) {
		debugxyz[id.x * 3 + 0] = coords.x;
		debugxyz[id.x * 3 + 1] = coords.y;
		debugxyz[id.x * 3 + 2] = coords.z;
	}
}
`
}
