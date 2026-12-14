// Browser parsing/preprocessing checks without a browser or network connection.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const meta = JSON.parse(fs.readFileSync('docs/assets/model.json', 'utf8'));
const elements = new Map();
const context = vm.createContext({
  console, TextDecoder, Float32Array, Uint8Array, DataView, ArrayBuffer, Math, Number, Promise,
  document: {getElementById(id) {
    if (!elements.has(id)) elements.set(id, {value: 'Y', addEventListener() {}, classList: {toggle() {}, add() {}, remove() {}}});
    return elements.get(id);
  }},
  window: {addEventListener() {}},
  fetch: async () => ({ok: true, json: async () => meta}),
});
vm.runInContext(fs.readFileSync('docs/app.js', 'utf8'), context);
const arrayBuffer = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const points = Array.from({length: 16}, (_, i) => [i / 16, i % 3, -i / 32]);
const ascii = Buffer.from('ply\nformat ascii 1.0\nelement vertex 16\nproperty float x\nproperty float y\nproperty float z\nend_header\n' + points.map(p => p.join(' ')).join('\n'));
assert.equal(JSON.stringify(context.parsePLY(arrayBuffer(ascii))), JSON.stringify(points));
const header = Buffer.from('ply\nformat binary_little_endian 1.0\nelement vertex 16\nproperty uchar red\nproperty float z\nproperty float x\nproperty float y\nend_header\n');
const binary = Buffer.alloc(header.length + points.length * 13);
header.copy(binary);
points.forEach(([x, y, z], i) => {const offset = header.length + i * 13; binary.writeUInt8(128, offset); binary.writeFloatLE(z, offset + 1); binary.writeFloatLE(x, offset + 5); binary.writeFloatLE(y, offset + 9);});
assert.equal(JSON.stringify(context.parsePLY(arrayBuffer(binary))), JSON.stringify(points));
const pcd = 'FIELDS z x y\nCOUNT 1 1 1\nDATA ascii\n' + points.map(([x, y, z]) => `${z} ${x} ${y}`).join('\n');
assert.equal(JSON.stringify(context.parsePCD(pcd)), JSON.stringify(points));
const npyHeader = Buffer.from("{'descr': '<f4', 'fortran_order': False, 'shape': (16, 3), }\n");
const npy = Buffer.alloc(10 + npyHeader.length + points.length * 12);
Buffer.from([147, 78, 85, 77, 80, 89, 1, 0]).copy(npy); npy.writeUInt16LE(npyHeader.length, 8); npyHeader.copy(npy, 10);
points.flat().forEach((n, i) => npy.writeFloatLE(n, 10 + npyHeader.length + i * 4));
assert.equal(JSON.stringify(context.parseNPY(arrayBuffer(npy))), JSON.stringify(points));
assert.throws(() => context.parsePCD('FIELDS x y z\nDATA binary\n'), /Binary PCD/);
assert.throws(() => context.clean([[1, 2, 3]]), /16 finite/);
assert.throws(() => context.prepare(Array.from({length: 16}, () => [1, 1, 1]), meta), /one position/);
const demo = context.chair();
assert.equal(demo.length, 2048);
const input = context.prepare(demo, meta);
const shifted = context.prepare(demo.map(p => p.map(x => x * 4 + 10)), meta);
assert.equal(input.length, 3072);
assert.ok(input.every((v, i) => Math.abs(v - shifted[i]) < 0.00001));
assert.ok(input.every(Number.isFinite));
assert.equal(new Set(meta.sample_indices_2048).size, 1024);
assert.equal(meta.classes.length, 40);
console.log('WEB CHECKS PASSED: ASCII/binary PLY, NPY, PCD, invalid input, deterministic sampling and normalization');
