/* The page: takes files, decodes them in the browser, and hands them to worker.js / forensics.js and report.js. */
(function () {
  "use strict";
  const $ = id => document.getElementById(id), W = window.WhyFlagged, root = document.documentElement, dark = () => root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  const label = () => { $("theme").textContent = dark() ? "Light mode" : "Dark mode"; };
  $("theme").addEventListener("click", () => { root.dataset.theme = dark() ? "light" : "dark"; label(); }); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", label); label();

  /* Worker offloads DSP off the UI thread over http(s); file:// blocks Workers so falls back cleanly to chunked async execution. */
  let worker = null, workerBroken = location.protocol === "file:", jobSeq = 0;
  const pending = new Map();
  function getWorker() {
    if (workerBroken) return null;
    if (worker) return worker;
    try {
      worker = new Worker("worker.js");
      worker.onmessage = e => {
        const { id, type, value, result, message } = e.data, p = pending.get(id);
        if (!p) return;
        if (type === "progress") p.onProgress(value);
        else { pending.delete(id); if (type === "done") p.resolve(result); else p.reject(new Error(message || "Worker error")); }
      };
      worker.onerror = () => { workerBroken = true; worker = null; for (const [, p] of pending) p.fallback(); pending.clear(); };
      return worker;
    } catch { workerBroken = true; return null; }
  }

  function runInWorkerOrLocal(mode, payload, onProgress, localFn) {
    const w = getWorker();
    if (!w) return localFn();
    return new Promise((resolve, reject) => {
      const id = ++jobSeq;
      pending.set(id, { onProgress, resolve, reject, fallback: () => localFn().then(resolve, reject) });
      try { w.postMessage({ id, mode, payload }); }
      catch { pending.delete(id); workerBroken = true; localFn().then(resolve, reject); }
    });
  }

  /* Decode at the file's own rate: resampling first would hide the cliff an encoder left. */
  async function decode(file) {
    const buf = await file.arrayBuffer(), rate = W.headerRate(buf); let ctx;
    try { ctx = new OfflineAudioContext(1, 1, rate || 44100); } catch { ctx = new OfflineAudioContext(1, 1, 44100); }
    const a = await ctx.decodeAudioData(buf);
    const info = { name: file.name, seconds: a.duration, sample_rate: rate || a.sampleRate, channels: a.numberOfChannels, format: (file.name.split(".").pop() || "").toUpperCase() };
    return { channels: Array.from({ length: a.numberOfChannels }, (_, i) => a.getChannelData(i)), rate: a.sampleRate, info };
  }

  const sha256 = async file => { try { return [...new Uint8Array(await crypto.subtle.digest("SHA-256", await file.arrayBuffer()))].map(b => b.toString(16).padStart(2, "0")).join(""); } catch { return null; } };      // some browsers refuse this on file://; the letter then leaves it out

  function attachExport(holder, data, stem, file) {
    const header = holder.querySelector(".result > header");
    if (!header) return;
    const bar = document.createElement("div"); bar.className = "result-bar";
    const textWrap = document.createElement("div"); while (header.firstChild) textWrap.append(header.firstChild);
    const acts = document.createElement("div"); acts.className = "actions";
    const dl = document.createElement("button"); dl.type = "button"; dl.textContent = "Download JSON";
    dl.addEventListener("click", () => {
      const blob = new Blob([JSON.stringify({ tool: "whyflagged", ...data }, null, 1)], { type: "application/json" });
      const u = URL.createObjectURL(blob), a = document.createElement("a"); a.href = u; a.download = `${stem}.whyflagged.json`; a.click(); setTimeout(() => URL.revokeObjectURL(u), 2000);
    });
    const pr = document.createElement("button"); pr.type = "button"; pr.textContent = "Print / PDF";
    pr.addEventListener("click", () => window.print());
    if (file) {
      const ap = document.createElement("button"); ap.type = "button"; ap.textContent = "Write an appeal"; let letter = null;
      ap.addEventListener("click", async () => {
        ap.disabled = true;
        if (!letter) { const d = new Date(), two = v => String(v).padStart(2, "0"); letter = W.renderAppeal(holder, { made: `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`, sha256: await sha256(file), result: data }, WHYFLAGGED_TEXTS.appeal); }
        ap.disabled = false; scrollTo(letter); letter.querySelector("input").focus({ preventScroll: true });
      });
      acts.append(ap);
    }
    acts.append(dl, pr); bar.append(textWrap, acts); header.append(bar);
  }

  async function run(file) {
    const box = document.createElement("div"), text = document.createElement("div"), bar = document.createElement("progress"); box.className = "job"; bar.max = 1; bar.value = 0; text.textContent = `Reading ${file.name}`; box.append(text, bar); $("jobs").append(box);
    try {
      const a = await decode(file); text.textContent = `Measuring ${file.name}`;
      const res = await runInWorkerOrLocal("scan", a, p => { bar.value = p; }, async () => {
        const m = W.summarise(await W.measure(a.channels, a.rate, p => { bar.value = p; }));
        return { file: a.info, ...m, findings: W.findings(m, a.info) };
      });
      const holder = document.createElement("div"); $("results").prepend(holder); W.render(holder, res); attachExport(holder, res, file.name.replace(/\.[^.]+$/, ""), file); box.remove(); return holder;
    } catch (e) {
      bar.remove(); box.classList.add("error"); console.error(e);
      text.textContent = e.name === "EncodingError" ? `Your browser cannot decode ${file.name}. Convert it to WAV or FLAC and try again.` : `Could not analyse ${file.name}: ${e.message}`;
    }
  }

  async function runCompare(fileA, fileB) {
    const box = document.createElement("div"), text = document.createElement("div"), bar = document.createElement("progress"); box.className = "job"; bar.max = 1; bar.value = 0; text.textContent = `Reading ${fileA.name} and ${fileB.name}`; box.append(text, bar); $("jobs").append(box);
    try {
      const a = await decode(fileA), b = await decode(fileB); text.textContent = `Comparing ${fileA.name} \u2192 ${fileB.name}`;
      const res = await runInWorkerOrLocal("compare", { a, b }, p => { bar.value = p; }, () => W.compare(a.channels, a.rate, a.info, b.channels, b.rate, b.info, p => { bar.value = p; }));
      const holder = document.createElement("div"); $("results").prepend(holder); W.renderCompare(holder, res); attachExport(holder, res, `${fileA.name.replace(/\.[^.]+$/, "")}_vs_${fileB.name.replace(/\.[^.]+$/, "")}`); box.remove(); return holder;
    } catch (e) {
      bar.remove(); box.classList.add("error"); console.error(e);
      text.textContent = e.name === "EncodingError" ? `Your browser cannot decode one of these files. Convert to WAV or FLAC and try again.` : `Could not compare: ${e.message}`;
    }
  }

  /* Mode switcher & Compare pickers */
  let mode = "scan", cmpA = null, cmpB = null;
  const setMode = next => {
    mode = next;
    $("tab-scan").classList.toggle("active", mode === "scan"); $("tab-scan").setAttribute("aria-selected", String(mode === "scan"));
    $("tab-compare").classList.toggle("active", mode === "compare"); $("tab-compare").setAttribute("aria-selected", String(mode === "compare"));
    $("drop").hidden = mode !== "scan"; $("compare-box").hidden = mode !== "compare";
  };
  $("tab-scan").addEventListener("click", () => setMode("scan"));
  $("tab-compare").addEventListener("click", () => setMode("compare"));
  const setBefore = f => { cmpA = f; $("name-before").textContent = f ? f.name : "Drop a file here, or choose one"; $("run-compare").disabled = !(cmpA && cmpB); };
  const setAfter = f => { cmpB = f; $("name-after").textContent = f ? f.name : "Drop a file here, or choose one"; $("run-compare").disabled = !(cmpA && cmpB); };
  $("file-before").addEventListener("change", e => { if (e.target.files[0]) setBefore(e.target.files[0]); e.target.value = ""; });
  $("file-after").addEventListener("change", e => { if (e.target.files[0]) setAfter(e.target.files[0]); e.target.value = ""; });
  const wireSlot = (el, setter) => {
    for (const t of ["dragenter", "dragover"]) el.addEventListener(t, e => { e.preventDefault(); e.stopPropagation(); el.classList.add("over"); });
    for (const t of ["dragleave", "drop"]) el.addEventListener(t, e => { e.preventDefault(); e.stopPropagation(); el.classList.remove("over"); });
    el.addEventListener("drop", e => { if (e.dataTransfer.files[0]) setter(e.dataTransfer.files[0]); });
  };
  wireSlot($("drop-before"), setBefore); wireSlot($("drop-after"), setAfter);

  let queue = Promise.resolve();
  const scrollTo = el => { if (el) el.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); };
  const add = files => { for (const f of files) queue = queue.then(() => run(f)).then(scrollTo); };
  $("run-compare").addEventListener("click", () => { if (cmpA && cmpB) { const a = cmpA, b = cmpB; queue = queue.then(() => runCompare(a, b)).then(scrollTo); } });
  $("files").addEventListener("change", e => { add([...e.target.files]); e.target.value = ""; });
  for (const t of ["dragenter", "dragover"]) document.addEventListener(t, e => { e.preventDefault(); if (mode === "scan") $("drop").classList.add("over"); });
  for (const t of ["dragleave", "drop"]) document.addEventListener(t, e => { e.preventDefault(); if (t === "drop" || !e.relatedTarget) $("drop").classList.remove("over"); });
  document.addEventListener("drop", e => {
    e.preventDefault();
    const fs = [...e.dataTransfer.files]; if (!fs.length) return;
    if (mode === "scan") add(fs);
    else if (fs.length >= 2) { setBefore(fs[0]); setAfter(fs[1]); }
    else if (!cmpA) setBefore(fs[0]); else setAfter(fs[0]);
  });
})();
