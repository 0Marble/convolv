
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

		const output = await webgpu_net.eval(input);
		const output_ctx = output_canvas.getContext("2d");
		const res = output_ctx.createImageData(output.w, output.h);

		for (let i = 0; i < output.w * output.h; i++) {
			const r = output.data[i] * 255;
			res.data[i * 4] = r;
			res.data[i * 4 + 1] = r;
			res.data[i * 4 + 2] = r;
			res.data[i * 4 + 3] = 255;
		}
		output_ctx.putImageData(res, 0, 0);
	});
}

function init() {
	init_drawing();
	init_compute();
}
