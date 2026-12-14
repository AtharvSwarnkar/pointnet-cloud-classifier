"use strict";
const $ = id => document.getElementById(id);
let cloud = null, cloudName = "", sessionPromise = null, metadataPromise = null, result = null, busy = false;
const MAX_POINTS = 500000;
function status(message, error = false) { $("status").textContent = message; $("status").classList.toggle("error", error); }
function randomGenerator(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let n = Math.imul(seed ^ seed >>> 15, 1 | seed); n = n + Math.imul(n ^ n >>> 7, 61 | n) ^ n; return ((n ^ n >>> 14) >>> 0) / 4294967296; }; }
function clean(points) {
  if (points.length > MAX_POINTS) throw Error("Please reduce the cloud to 500,000 points or fewer.");
  const finite = points.filter(p => p.length >= 3).map(p => p.slice(0, 3).map(Math.fround)).filter(p => p.every(Number.isFinite));
  if (finite.length < 16) throw Error("At least 16 finite XYZ points are required.");
  return finite;
}
function numericRows(text, columns = [0, 1, 2], delimiter = /\s+/) {
  const points = [];
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const values = trimmed.split(delimiter).map(Number);
    if (values.length <= Math.max(...columns)) throw Error("Each row must contain XYZ coordinates; remove column headers.");
    points.push(columns.map(i => values[i]));
    if (points.length > MAX_POINTS) throw Error("This cloud has too many points; the browser limit is 500,000.");
  }
  return points;
}
const TYPES = {
  char: [1, "getInt8"], int8: [1, "getInt8"], uchar: [1, "getUint8"], uint8: [1, "getUint8"],
  short: [2, "getInt16"], int16: [2, "getInt16"], ushort: [2, "getUint16"], uint16: [2, "getUint16"],
  int: [4, "getInt32"], int32: [4, "getInt32"], uint: [4, "getUint32"], uint32: [4, "getUint32"],
  float: [4, "getFloat32"], float32: [4, "getFloat32"], double: [8, "getFloat64"], float64: [8, "getFloat64"]
};
function parsePLY(buffer) {
  const head = new TextDecoder().decode(buffer.slice(0, Math.min(buffer.byteLength, 65536)));
  const end = /end_header\r?\n/.exec(head);
  if (!head.startsWith("ply") || !end) throw Error("Invalid PLY header.");
  const offset = end.index + end[0].length;
  let format, count = 0, element = "", preceding = false;
  const properties = [];
  for (const line of head.slice(0, end.index).split(/\r?\n/)) {
    const fields = line.trim().split(/\s+/);
    if (fields[0] === "format") format = fields[1];
    if (fields[0] === "element") {
      if (!count && fields[1] !== "vertex" && Number(fields[2]) > 0) preceding = true;
      element = fields[1];
      if (element === "vertex") count = Number(fields[2]);
    }
    if (fields[0] === "property" && element === "vertex") {
      if (fields[1] === "list") throw Error("PLY vertex list properties are unsupported; export XYZ scalar vertices.");
      if (!TYPES[fields[1]]) throw Error("Unsupported PLY property type: " + fields[1]);
      properties.push({name: fields[2], type: TYPES[fields[1]]});
    }
  }
  if (preceding) throw Error("PLY must store its vertex element first.");
  if (!Number.isInteger(count) || count < 16 || count > MAX_POINTS) throw Error("PLY needs between 16 and 500,000 vertices.");
  const indices = ["x", "y", "z"].map(a => properties.findIndex(p => p.name === a));
  if (indices.some(i => i < 0)) throw Error("PLY vertices need x, y and z properties.");
  if (format === "ascii") {
    const lines = new TextDecoder().decode(buffer.slice(offset)).trim().split(/\r?\n/).slice(0, count);
    if (lines.length < count) throw Error("PLY vertex data is truncated.");
    return numericRows(lines.join("\n"), indices);
  }
  if (!["binary_little_endian", "binary_big_endian"].includes(format)) throw Error("Unsupported PLY encoding.");
  const little = format === "binary_little_endian", positions = [];
  let stride = 0;
  for (const property of properties) { positions.push(stride); stride += property.type[0]; }
  if (offset + count * stride > buffer.byteLength) throw Error("PLY vertex data is truncated.");
  const view = new DataView(buffer), points = [];
  for (let i = 0; i < count; i++) points.push(indices.map(k => view[properties[k].type[1]](offset + i * stride + positions[k], little)));
  return points;
}
function parseNPY(buffer) {
  const bytes = new Uint8Array(buffer), view = new DataView(buffer);
  if (bytes[0] !== 147 || String.fromCharCode(...bytes.slice(1, 6)) !== "NUMPY") throw Error("Invalid NPY header.");
  const major = bytes[6];
  if (![1, 2, 3].includes(major)) throw Error("Unsupported NPY version.");
  const start = major === 1 ? 10 : 12, length = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const header = new TextDecoder().decode(buffer.slice(start, start + length));
  const shapeMatch = /['"]shape['"]\s*:\s*\(([^)]*)\)/.exec(header);
  const typeMatch = /['"]descr['"]\s*:\s*['"]([<>=|])([fiu])(\d+)['"]/.exec(header);
  if (!shapeMatch || !typeMatch || /fortran_order['"]\s*:\s*True/.test(header)) throw Error("Use a standard numeric N×3 array with C ordering, without object data.");
  const shape = shapeMatch[1].split(",").map(s => s.trim()).filter(Boolean).map(Number);
  if (shape.length !== 2 || shape[1] < 3 || shape[0] > MAX_POINTS) throw Error("NPY must be N×3 (extra columns allowed), with no more than 500,000 points.");
  const size = Number(typeMatch[3]), key = typeMatch[2] + size;
  const readers = {f4: "getFloat32", f8: "getFloat64", i1: "getInt8", u1: "getUint8", i2: "getInt16", u2: "getUint16", i4: "getInt32", u4: "getUint32"};
  if (!readers[key]) throw Error("Use float32 or float64 NPY coordinates (64-bit integers are unsupported).");
  const offset = start + length, little = typeMatch[1] !== ">";
  if (offset + shape[0] * shape[1] * size > buffer.byteLength) throw Error("NPY data is truncated.");
  const points = [];
  for (let i = 0; i < shape[0]; i++) points.push([0, 1, 2].map(k => view[readers[key]](offset + (i * shape[1] + k) * size, little)));
  return points;
}
function parsePCD(text) {
  const lines = text.split(/\r?\n/); let fields, start;
  for (let i = 0; i < lines.length; i++) {
    const row = lines[i].trim().split(/\s+/), key = row[0].toUpperCase();
    if (key === "FIELDS") fields = row.slice(1);
    if (key === "COUNT" && row.slice(1).some(n => Number(n) !== 1)) throw Error("PCD field counts must be 1; export as PLY.");
    if (key === "DATA") { if (row[1].toLowerCase() !== "ascii") throw Error("Binary PCD is unsupported; export it as PLY."); start = i + 1; break; }
  }
  if (!fields || start === undefined) throw Error("PCD needs FIELDS and DATA ascii headers.");
  const columns = ["x", "y", "z"].map(a => fields.indexOf(a));
  if (columns.some(i => i < 0)) throw Error("PCD must contain x, y and z fields.");
  return numericRows(lines.slice(start).join("\n"), columns);
}
async function loadFile(file) {
  if (!file || busy) return;
  try {
    if (file.size > 20 * 1024 * 1024) throw Error("Please choose a file smaller than 20 MB.");
    status("Reading your cloud…");
    const extension = file.name.split(".").pop().toLowerCase(), buffer = await file.arrayBuffer();
    let points;
    if (extension === "ply") points = parsePLY(buffer);
    else if (extension === "npy") points = parseNPY(buffer);
    else if (extension === "pcd") points = parsePCD(new TextDecoder().decode(buffer));
    else if (["xyz", "txt", "csv"].includes(extension)) points = numericRows(new TextDecoder().decode(buffer), [0, 1, 2], extension === "csv" ? /\s*,\s*/ : /\s+/);
    else throw Error("Choose a PLY, XYZ, TXT, CSV, NPY or ASCII PCD file.");
    await setCloud(clean(points), file.name);
  } catch (error) { status(error.message, true); }
}
function oriented(points) {
  const up = $("up-axis").value;
  return points.map(([x, y, z]) => up === "Z" ? [x, z, -y] : up === "X" ? [-y, x, z] : [x, y, z]);
}
async function render() {
  if (!cloud) return;
  if (!window.Plotly) throw Error("The 3D viewer could not load. Check your connection and reload.");
  const points = oriented(cloud), skip = Math.max(1, Math.ceil(points.length / 12000));
  const shown = points.filter((_, i) => i % skip === 0);
  await Plotly.react("plot", [{type: "scatter3d", mode: "markers", x: shown.map(p => p[0]), y: shown.map(p => p[1]), z: shown.map(p => p[2]),
    marker: {size: 2.2, color: shown.map(p => p[1]), colorscale: [[0, "#467b78"], [.5, "#91e5c7"], [1, "#d6e9a5"]], opacity: .9},
    hovertemplate: "X %{x:.3f}<br>Y %{y:.3f}<br>Z %{z:.3f}<extra></extra>"}], {
    margin: {l: 0, r: 0, t: 10, b: 0}, paper_bgcolor: "rgba(0,0,0,0)", font: {color: "#8d9eac", size: 10},
    scene: {aspectmode: "data", bgcolor: "rgba(0,0,0,0)", xaxis: {title: "X", gridcolor: "#24333c", zerolinecolor: "#32454c"},
      yaxis: {title: "Y (up)", gridcolor: "#24333c", zerolinecolor: "#32454c"}, zaxis: {title: "Z", gridcolor: "#24333c", zerolinecolor: "#32454c"},
      camera: {up: {x: 0, y: 1, z: 0}, eye: {x: 1.6, y: .8, z: 1.6}}}}, {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage"]});
}
async function setCloud(points, name) {
  cloud = points; cloudName = name; result = null;
  $("file-name").textContent = name;
  $("point-count").textContent = points.length.toLocaleString() + " POINTS";
  $("result").hidden = true; $("predict").disabled = false;
  await render(); status("Cloud ready. Click Classify object.");
}
function chair() {
  const rng = randomGenerator(73), points = [];
  const box = (center, size, count) => {
    for (let i = 0; i < count; i++) {
      const p = size.map(s => (rng() - .5) * s), face = Math.floor(rng() * 6), axis = Math.floor(face / 2);
      p[axis] = size[axis] * (face % 2 ? .5 : -.5);
      points.push(p.map((v, k) => Math.fround(v + center[k])));
    }
  };
  box([0, .05, 0], [.9, .1, .85], 650);
  box([0, .57, -.38], [.9, 1, .08], 650);
  for (const x of [-.36, .36]) for (const z of [-.31, .31]) box([x, -.43, z], [.09, .9, .09], 187);
  return points;
}
function metadata() {
  if (!metadataPromise) metadataPromise = fetch("assets/model.json").then(r => { if (!r.ok) throw Error("Model metadata could not be loaded."); return r.json(); }).catch(error => { metadataPromise = null; throw error; });
  return metadataPromise;
}
async function session() {
  if (!sessionPromise) sessionPromise = (async () => {
    if (!window.ort) throw Error("The inference runtime could not load. Check your connection and reload.");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    return ort.InferenceSession.create("assets/pointnet.onnx", {executionProviders: ["wasm"], graphOptimizationLevel: "all"});
  })().catch(error => { sessionPromise = null; throw error; });
  return sessionPromise;
}
function prepare(points, meta) {
  const mean = [0, 0, 0];
  for (const p of points) for (let k = 0; k < 3; k++) mean[k] += p[k] / points.length;
  const centered = points.map(p => p.map((v, k) => v - mean[k]));
  let radius = 0;
  for (const p of centered) radius = Math.max(radius, Math.hypot(...p));
  if (radius < 1e-10) throw Error("The points all occupy one position. A 3D shape is required.");
  let indices;
  if (points.length === 2048) indices = meta.sample_indices_2048;
  else {
    const rng = randomGenerator(0);
    if (points.length < 1024) indices = Array.from({length: 1024}, () => Math.floor(rng() * points.length));
    else {
      indices = Array.from({length: points.length}, (_, i) => i);
      for (let i = 0; i < 1024; i++) { const j = i + Math.floor(rng() * (indices.length - i)); [indices[i], indices[j]] = [indices[j], indices[i]]; }
      indices = indices.slice(0, 1024);
    }
  }
  const input = new Float32Array(3072);
  for (let i = 0; i < 1024; i++) for (let k = 0; k < 3; k++) input[i * 3 + k] = centered[indices[i]][k] / radius;
  return input;
}
function setBusy(value) { busy = value; $("predict").disabled = value || !cloud; $("demo").disabled = value; $("file").disabled = value; $("up-axis").disabled = value; }
async function classify() {
  if (!cloud || busy) return;
  setBusy(true); $("result").hidden = true;
  try {
    status("Loading the trained model… First use downloads about 14 MB plus the runtime.");
    const [model, meta] = await Promise.all([session(), metadata()]);
    status("Classifying your object on this device…");
    const input = prepare(oriented(cloud), meta), start = performance.now();
    const outputs = await model.run({points: new ort.Tensor("float32", input, [1, 1024, 3])});
    const logits = Array.from(outputs.logits.data), largest = Math.max(...logits), exp = logits.map(x => Math.exp(x - largest)), total = exp.reduce((a, b) => a + b, 0);
    const scores = exp.map((v, i) => ({class: meta.classes[i], score: v / total})).sort((a, b) => b.score - a.score);
    const elapsed = Math.round(performance.now() - start);
    result = {predicted_class: scores[0].class, model_score: scores[0].score, top_predictions: scores.slice(0, 5), input_points: cloud.length, sampled_points: 1024, source: cloudName, upright_axis: $("up-axis").value, inference_ms: elapsed, runtime: "ONNX Runtime Web / WASM", checkpoint_epoch: meta.checkpoint_epoch};
    $("prediction").textContent = scores[0].class.replaceAll("_", " ").replace(/\b\w/g, s => s.toUpperCase());
    $("result-detail").textContent = "Model score · " + (scores[0].score * 100).toFixed(1) + "% · Not calibrated certainty";
    $("scores").replaceChildren();
    for (const item of scores.slice(0, 3)) {
      const row = document.createElement("div"), label = document.createElement("div"), title = document.createElement("span"), value = document.createElement("span"), bar = document.createElement("div"), fill = document.createElement("span");
      row.className = "score"; label.className = "score-label"; bar.className = "bar";
      title.textContent = item.class.replaceAll("_", " "); value.textContent = (item.score * 100).toFixed(1) + "%"; fill.style.width = item.score * 100 + "%";
      label.append(title, value); bar.append(fill); row.append(label, bar); $("scores").append(row);
    }
    $("timing").textContent = elapsed.toLocaleString() + " ms · 1,024 sampled points";
    $("result").hidden = false; status("Prediction ready. Your point cloud stayed on this device.");
  } catch (error) { console.error(error); status("Could not classify: " + error.message + ". Try reloading or use the local Python app.", true); }
  finally { setBusy(false); }
}
$("file").addEventListener("change", e => loadFile(e.target.files[0]));
$("demo").addEventListener("click", async () => { try { $("up-axis").value = "Y"; await setCloud(chair(), "Generated chair · 2,048 points"); } catch (error) { status(error.message, true); } });
$("up-axis").addEventListener("change", async () => { $("result").hidden = true; result = null; try { await render(); if (cloud) status("Orientation updated. Classify again to refresh the result."); } catch (error) { status(error.message, true); } });
$("predict").addEventListener("click", classify);
$("download").addEventListener("click", () => {
  if (!result) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: "application/json"})), link = document.createElement("a");
  link.href = url; link.download = "pointnet-prediction.json"; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
for (const event of ["dragenter", "dragover"]) $("dropzone").addEventListener(event, e => { e.preventDefault(); $("dropzone").classList.add("dragging"); });
for (const event of ["dragleave", "drop"]) $("dropzone").addEventListener(event, e => { e.preventDefault(); $("dropzone").classList.remove("dragging"); if (event === "drop") loadFile(e.dataTransfer.files[0]); });
window.addEventListener("resize", () => { if (cloud && window.Plotly) Plotly.Plots.resize("plot"); });
metadata().then(meta => { $("classes").textContent = meta.classes.map(c => c.replaceAll("_", " ")).join(" · "); }).catch(() => {});
