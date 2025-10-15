import * as dataflow from "./dataflow.js"
import * as gpu from "./gpu.js"
import { ImgSourceNode } from "./img_source_node.js";
import { ImgViewNode } from "./img_view_node.js";

await gpu.init();

const img_src = new ImgSourceNode();
const df1 = new dataflow.Node(img_src);
img_src.post_init(df1, document.getElementById("img1"));

const img_view = new ImgViewNode();
const df2 = new dataflow.Node(img_view);
img_view.post_init(df2, document.getElementById("img2"));

setTimeout(() => {
	dataflow.Node.connect(new dataflow.Port(df1, "R", "out"), new dataflow.Port(df2, "B", "in"));
	dataflow.Node.connect(new dataflow.Port(df1, "G", "out"), new dataflow.Port(df2, "R", "in"));
	dataflow.Node.connect(new dataflow.Port(df1, "B", "out"), new dataflow.Port(df2, "G", "in"));
}, 10 * 1000);
