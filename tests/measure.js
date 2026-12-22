// node tests/measure.js <raw float32, interleaved> <channels> <rate>  -> JSON of what both versions must agree on
const fs = require("fs"), W = require("../web/forensics.js"), F = require("../web/findings.js"), [, , path, ch, sr] = process.argv, b = fs.readFileSync(path), x = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), c = +ch;
const channels = Array.from({ length: c }, (_, k) => Float32Array.from({ length: x.length / c }, (_, i) => x[i * c + k])), file = { name: "x", seconds: x.length / c / +sr, sample_rate: +sr, channels: c };
W.measure(channels, +sr).then(m => { const r = W.summarise(m); console.log(JSON.stringify({ level: r.level, silence: r.silence, cutoff: r.cutoff, comb: r.comb, timeline: r.timeline, findings: F.findings(r, file) })); });
