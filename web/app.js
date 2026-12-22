/* The page: takes files, decodes them in the browser, and hands them to forensics.js and report.js. */
(function () {
  "use strict";
  const $ = id => document.getElementById(id), W = window.WhyFlagged, root = document.documentElement, dark = () => root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  const label = () => { $("theme").textContent = dark() ? "Light mode" : "Dark mode"; };
  $("theme").addEventListener("click", () => { root.dataset.theme = dark() ? "light" : "dark"; label(); }); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", label); label();

  /* Decode at the file's own rate: resampling first would hide the cliff an encoder left. */
  async function decode(file) {
    const buf = await file.arrayBuffer(), rate = W.headerRate(buf); let ctx;
    try { ctx = new OfflineAudioContext(1, 1, rate || 44100); } catch { ctx = new OfflineAudioContext(1, 1, 44100); }
    const a = await ctx.decodeAudioData(buf);
    return { channels: Array.from({ length: a.numberOfChannels }, (_, i) => a.getChannelData(i)), rate: a.sampleRate, native: rate, seconds: a.duration };
  }

  async function run(file) {
    const box = document.createElement("div"), text = document.createElement("div"), bar = document.createElement("progress"); box.className = "job"; bar.max = 1; bar.value = 0; text.textContent = `Reading ${file.name}`; box.append(text, bar); $("jobs").append(box);
    try {
      const a = await decode(file); text.textContent = `Measuring ${file.name}`;
      const m = W.summarise(await W.measure(a.channels, a.rate, p => { bar.value = p; })), info = { name: file.name, seconds: a.seconds, sample_rate: a.native || a.rate, channels: a.channels.length, format: (file.name.split(".").pop() || "").toUpperCase() };
      const holder = document.createElement("div"); $("results").prepend(holder); W.render(holder, { file: info, ...m, findings: W.findings(m, info) }); box.remove(); return holder;
    } catch (e) {
      bar.remove(); box.classList.add("error"); console.error(e);
      text.textContent = e.name === "EncodingError" ? `Your browser cannot decode ${file.name}. Convert it to WAV or FLAC and try again.` : `Could not analyse ${file.name}: ${e.message}`;
    }
  }
  let queue = Promise.resolve();
  const add = files => { for (const f of files) queue = queue.then(() => run(f)).then(el => { if (el) el.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); }); };
  $("files").addEventListener("change", e => { add([...e.target.files]); e.target.value = ""; });
  for (const t of ["dragenter", "dragover"]) document.addEventListener(t, e => { e.preventDefault(); $("drop").classList.add("over"); });
  for (const t of ["dragleave", "drop"]) document.addEventListener(t, e => { e.preventDefault(); if (t === "drop" || !e.relatedTarget) $("drop").classList.remove("over"); });
  document.addEventListener("drop", e => add([...e.dataTransfer.files]));
})();
