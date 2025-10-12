
function init_drawing() {
	const canvas = document.getElementById("drawing_area");
	let mouse_state = {
		do_drawing: false,
	};
	canvas.addEventListener("contextmenu", e => e.preventDefault());
	canvas.addEventListener("mousedown", () => {
		mouse_state.do_drawing = true;
	});
	canvas.addEventListener("mouseup", () => {
		mouse_state.do_drawing = false;
	});

	const ctx = canvas.getContext("2d");
	ctx.fillStyle = "black";
	ctx.fillRect(0, 0, 28, 28);
	// ctx.fillStyle = "white";
	// ctx.fillRect(5, 5, 5, 5);
	canvas.addEventListener("mousemove", (e) => {
		if (mouse_state.do_drawing) {
			let radius = 1;
			if (e.buttons == 1) {
				ctx.fillStyle = "white";
			} else {
				ctx.fillStyle = "black";
				radius = 3;
			}
			ctx.fillRect(e.offsetX / 10 - radius / 2, e.offsetY / 10 - radius / 2, radius, radius);
		}
	});

	const clear_button = document.getElementById("clear_button");
	clear_button.addEventListener("click", () => {
		ctx.fillStyle = "black";
		ctx.fillRect(0, 0, 28, 28);
	});
}

function init_compute() {
	init_webgpu().then(() => { });
	const input_canvas = document.getElementById("drawing_area");
	const output_canvas = document.getElementById("output_area");
	const eval_button = document.getElementById("eval_button");
	eval_button.addEventListener("click", async () => {
		const input_ctx = input_canvas.getContext("2d");
		const img = input_ctx.getImageData(0, 0, 28, 28);
		const input = new Float32Array(28 * 28);
		for (let i = 0; i < 28 * 28; i++) {
			const r = img.data[i * 4];
			input[i] = r / 255.0;
		}

		const frames_div = document.getElementById("frames");
		const children = []
		for (const child of frames_div.children) children.push(child);
		for (const child of children) child.remove();

		const output = await webgpu_net.eval(input);
		for (let i = 0; i < output.length; i++) {
			const frame = output[i];
			const frame_div = document.createElement("div");
			frames_div.appendChild(frame_div);
			const stage_desc = document.createElement("p");
			stage_desc.textContent = `Stage ${i + 1}: ${frame.w}x${frame.h}x${frame.ch}`;
			frame_div.appendChild(stage_desc);
			for (let j = 0; j < frame.ch; j++) {
				const canvas = document.createElement("canvas");
				canvas.width = frame.w;
				canvas.height = frame.h;
				canvas.style = `border:1px solid #000000; width:${frame.w * 10}; height:${frame.h * 10};image-rendering: pixelated;`;
				frame_div.appendChild(canvas);

				const ctx = canvas.getContext("2d");
				const img = ctx.createImageData(frame.w, frame.h);
				for (let y = 0; y < frame.h; y++) {
					for (let x = 0; x < frame.w; x++) {
						const idx = y * frame.w * frame.ch + x * frame.ch + j;
						const color = frame.frame[idx] * 255;
						img.data[4 * (y * frame.w + x) + 0] = color;
						img.data[4 * (y * frame.w + x) + 1] = color;
						img.data[4 * (y * frame.w + x) + 2] = color;
						img.data[4 * (y * frame.w + x) + 3] = 255;
					}
				}
				ctx.putImageData(img, 0, 0);
			}
		}
	});
}

function init() {
	init_drawing();
	init_compute();
}
