const NUM_ELEMENTS = 1000;
const BUFFER_SIZE = NUM_ELEMENTS * 4;
const shader_source = `
@group(0) @binding(0) 
var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id)
  global_id : vec3u,

  @builtin(local_invocation_id)
  local_id : vec3u,
) {
  // Avoid accessing the buffer out of bounds
  if (global_id.x >= ${NUM_ELEMENTS}) {
    return;
  }

  output[global_id.x] = f32(global_id.x) * 1000. + f32(local_id.x);
}
`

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
	console.log("Aquired the GPU");

	const shader = device.createShaderModule({
		code: shader_source,
	});
	const work_buffer = device.createBuffer({
		size: BUFFER_SIZE,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
	});
	const output_buffer = device.createBuffer({
		size: BUFFER_SIZE,
		usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
	});
	const bind_group_layout = device.createBindGroupLayout({
		entries: [
			{
				binding: 0, // same as @binding(0) in the shader
				visibility: GPUShaderStage.COMPUTE,
				buffer: { type: "storage" },
			}
		]
	});
	const bind_group = device.createBindGroup({
		layout: bind_group_layout,
		entries: [
			{
				binding: 0,
				resource: { buffer: work_buffer }
			}
		],
	});
	const compute_pipeline = device.createComputePipeline({
		layout: device.createPipelineLayout({
			bindGroupLayouts: [bind_group_layout],
		}),
		compute: {
			module: shader,
			entryPoint: "main",
		},
	});

	const command_encoder = device.createCommandEncoder();

	const pass_encoder = command_encoder.beginComputePass();
	pass_encoder.setPipeline(compute_pipeline);
	pass_encoder.setBindGroup(0, bind_group);
	pass_encoder.dispatchWorkgroups(Math.ceil(NUM_ELEMENTS / 64));
	pass_encoder.end();

	command_encoder.copyBufferToBuffer(
		work_buffer,
		0,
		output_buffer,
		0,
		BUFFER_SIZE,
	);
	device.queue.submit([command_encoder.finish()]);

	await output_buffer.mapAsync(
		GPUMapMode.READ,
		0,
		BUFFER_SIZE,
	);
	const data = output_buffer.getMappedRange(0, BUFFER_SIZE).slice();
	output_buffer.unmap();
	console.log(new Float32Array(data));
}
