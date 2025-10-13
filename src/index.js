class Edge {
	static counter = 0;
	constructor(input, output) {
		Edge.counter += 1;
		this.index = Edge.counter;
		this.input = input;
		this.output = output;
		this.render();
	}

	render() {
		console.log(`Edge.render(${this.index})`);
		const edges = document.getElementById("edges_svg");
		const container = edges.getBoundingClientRect();
		const src = this.input.button.getBoundingClientRect();
		const dst = this.output.button.getBoundingClientRect();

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
		edges.appendChild(this.edge);
	}

	redraw() {
		this.edge.remove();
		this.render();
	}
}

class Node {
	static counter = 0;
	static all_nodes = new Set();
	static current_selected_port = null;

	constructor() {
		Node.counter += 1;
		this.index = Node.counter;
		this.kind = "empty";
		this.is_grayscale = false;
		this.data = null;
		this.ins = [new Set(), new Set(), new Set()];
		this.outs = [new Set(), new Set(), new Set()];

		this.x = 0;
		this.y = 0;

		Node.all_nodes.add(this);

		this.div = document.createElement("div");
		this.div.className = "graph_node";
		this.div.style = `top: ${this.y}; left: ${this.x};`;
		this.holder = document.createElement("div");
		this.div.addEventListener("dragstart", (event) => {
			event.dataTransfer.effectAllowed = "move";
		});
		this.div.draggable = true;
		this.div.addEventListener("dragend", (event) => {
			this.move_to(event.x, event.y);
		});
		this.div.appendChild(this.init_port_group("in"));
		this.contents = document.createElement("p");
		this.contents.textContent = `Node ${this.index}`;
		this.div.appendChild(this.contents);
		this.div.appendChild(this.init_port_group("out"));

		const graph_div = document.getElementById("graph_div");
		graph_div.appendChild(this.div);
		this.render();
	}

	init_port_group(kind) {
		const ports_div = document.createElement("div");
		const dims = ["R", "G", "B"];
		for (let i = 0; i < dims.length; i++) {
			const dim = dims[i];
			const button = document.createElement("button");
			const id = `${kind}_${this.index}_${i}`;
			const info = { button, node: this, channel: i, kind };
			button.id = id;
			button.addEventListener("click", () => {
				if (Node.current_selected_port === null) {
					Node.current_selected_port = info;
				} else if (Node.current_selected_port.kind !== info.kind) {
					if (info.kind == "in") {
						Node.add_output(Node.current_selected_port, info);
					} else {
						Node.add_output(info, Node.current_selected_port);
					}
					Node.current_selected_port = null;
				} else {
					// not connected
				}
			});
			button.textContent = dim;
			ports_div.appendChild(button);
		}
		return ports_div;
	}

	make_image_node(rgb_data) {
		this.kind = "image";
		this.data = rgb_data;
	}

	static add_output(input, output) {
		console.log(`Connecting ${input.node.index}@${input.channel} -> ${output.node.index}@${output.channel}`);
		const edge = new Edge(input, output);
		input.node.outs[input.channel].add(edge);
		if (output.node.kind === "image") {
			throw new Error("attempted to add an input to an 'image' kind node");
		}
		output.node.ins[output.channel].add(edge);
		if (output.node.kind === "empty") {
			output.node.kind = "kernel";
		}
	}

	render() {
		this.div.style = `top: ${this.y}; left: ${this.x};`;
	}

	move_to(x, y) {
		this.x = x;
		this.y = y;
		this.render();
		for (const port of this.ins) {
			for (const edge of port) {
				edge.redraw();
			}
		}
		for (const port of this.outs) {
			for (const edge of port) {
				edge.redraw();
			}
		}
	}
}

function init() {
	const new_node_button = document.getElementById("new_node_button");
	new_node_button.addEventListener("click", () => { new Node(); });
	const a = new Node();
	a.move_to(100, 100);
	const b = new Node();
	b.move_to(100, 300);
}
