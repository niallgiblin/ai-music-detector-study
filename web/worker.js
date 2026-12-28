/* Offloads WhyFlagged DSP measurements off the UI thread when served over http(s). file:// falls back to chunked main-thread execution in app.js. */
"use strict";
importScripts("texts.js", "forensics.js", "findings.js");

self.onmessage = async e => {
  const { id, mode, payload } = e.data;
  const progress = value => self.postMessage({ id, type: "progress", value });
  try {
    if (mode === "scan") {
      const { channels, rate, info } = payload;
      const m = self.WhyFlagged.summarise(await self.WhyFlagged.measure(channels, rate, progress));
      self.postMessage({ id, type: "done", result: { file: info, ...m, findings: self.WhyFlagged.findings(m, info) } });
    } else if (mode === "compare") {
      const { a, b } = payload;
      const result = await self.WhyFlagged.compare(a.channels, a.rate, a.info, b.channels, b.rate, b.info, progress);
      self.postMessage({ id, type: "done", result });
    }
  } catch (err) {
    self.postMessage({ id, type: "error", message: err && err.message ? err.message : String(err) });
  }
};
