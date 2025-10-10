

function do_increment() {
	const counter_elem = document.getElementById("counter");
	const cur = +counter_elem.innerText;
	counter_elem.innerText = cur + 1;
}

function init() {
	init_webgpu().then(() => { });
}
