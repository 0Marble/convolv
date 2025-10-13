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

	constructor(impl) {
		Node.counter += 1;
		this.index = Node.counter;
		this.impl = impl;
		this.ins = new Map();
		this.outs = new Map();
		this.x = 0;
		this.y = 0;
		this.impl.set_parent(this);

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

		right_group.appendChild(remove);
		right_group.appendChild(hide);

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

		if (!input.node.outs.has(input.channel)) {
			input.node.outs.set(input.channel, new Set());
		}
		if (!output.node.ins.has(output.channel)) {
			output.node.ins.set(output.channel, new Set());
		}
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
		for (const port of this.node.outs.values()) {
			for (const edge of port) {
				const other = edge.output.node.impl;
				if (!other.has_property("filter")) {
					console.warn("Image nodes can only output to Filter nodes");
					return false;
				}
			}
		}
		return true;
	}

	render(parent_div) {
		if (this.parent_div === null) {
			this.parent_div = parent_div;
			const label = document.createElement("label");
			const input = document.createElement("input");
			this.canvas = document.createElement("canvas");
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
					ctx.drawImage(
						img,
						0, 0, img.width, img.height,
						0, 0, this.canvas.width, this.canvas.height,
					);
					this.size = { w: img.width, h: img.height, known: true };
					this.node.on_div_updated();
					this.node.on_size_update();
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

	has_property(prop) {
		if (prop === "image" || prop === "image_src") {
			return true;
		} else {
			return false;
		}
	}

	compute_image_size() {
		return this.size;
	}
}

class ConvFilterNode {
	static counter = 0;

	constructor() {
		ConvFilterNode.counter += 1;

		this.index = ConvFilterNode.counter;
		this.in_port_names = ["o"];
		this.out_port_names = ["o"];
		this.parent_div = null;
		this.matrix = null;
		this.node = null;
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
	compute_image_size() {
		const port = this.node.ins.get("o");
		if (!port) {
			return { w: 0, h: 0, known: false };
		}
		const edge = port.values().next().value;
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

			for (let i = 0; i < dim_count; i++) {
				const input = document.createElement("input");
				input.type = "number";
				config_div.appendChild(input);
				input.value = "3";
				input.addEventListener("change", () => {
					const width = +inputs[0].value;
					const height = +inputs[1].value;
					this.redraw_matrix(width, height);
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
			this.redraw_matrix(3, 3);
		}
	}

	redraw_matrix(w, h) {
		this.w = w;
		this.h = h;
		this.node.on_size_update();

		console.log(`redraw_matrix(${w}, ${h})`);
		this.matrix = new Float32Array(w * h);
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
				input.value = "0";
				input.addEventListener("change", () => {
					const val = +input.value;
					this.matrix[j * w + i] = val;
				});
				data.appendChild(input);
			}
		}
		this.matrix_div.appendChild(table);
	}

	has_property(prop) {
		if (prop === "filter") {
			return true;
		} else {
			return false;
		}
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
				const other = edge.input.node.impl;
				if (!other.has_property("filter")) {
					console.warn("ImageView nodes can only take input from Filter nodes");
					return false;
				}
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

	has_property(prop) {
		if (prop === "image" || prop === "image_view") {
			return true;
		} else {
			return false;
		}
	}

	render(parent_div) {
		if (!this.parent_div) {
			this.canvas = document.createElement("canvas");
			this.parent_div = parent_div;
			parent_div.appendChild(this.canvas);
		}
	}
}

function init() {
	for (const { id, init_fn } of [
		{ id: "new_img_source", init_fn: () => new ImageSrcNode() },
		{ id: "new_img_view", init_fn: () => new ImageViewNode() },
		{ id: "new_conv_filter", init_fn: () => new ConvFilterNode() },
	]) {
		const b = document.getElementById(id);
		b.addEventListener("click", () => {
			const a = new Node(init_fn());
			a.move_to(0, 0);
		});
	}

	const a = new Node(new ImageSrcNode());
	a.move_to(100, 100);
	const b = new Node(new ConvFilterNode());
	b.move_to(100, 500);
	const c = new Node(new ImageViewNode());
	c.move_to(500, 500);

	Node.connect(new Port(a, "R", "out"), new Port(b, "o", "in"));
	Node.connect(new Port(b, "o", "out"), new Port(c, "R", "in"));
}
