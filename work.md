
# 1. Setup Phase

1. I have created a basic webapp with a button counter, that loads javascript from a file. 
2. Aquiring the GPU via WebGPU wasnt so easy, as I am on Linux, where no browser has it enabled by default. I enabled webgpu support in chromium, by changing these two settings:
- `chrome://flags/#enable-unsafe-webgpu`: enable webgpu support
- `chrome://flags/#unsafely-treat-insecure-origin-as-secure`: webgpu only works across https, and I am working remotely at the moment.
3. Copied and ran the compute pass example from MDN. What it does is that it fills a buffer on the GPU using the local/global envocation id, and then reads the buffer back to the CPU.
4. Wrote a convolution kernel. The idea is to show that its very easy to make fun applications on the web. The next step is to write a simple UI where you can chain together convolutions on an image the user uploads. For example, we have a place to upload a picture at the top, then we specify (with real-time eval?) what are the kernels we want to choose.
