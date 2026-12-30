/* Draws a result. Used by the web page and by the HTML reports of the command line. Everything that comes from a file goes in as text, never as HTML. */
(function (root) {
  "use strict";
  const NS = "http://www.w3.org/2000/svg", LEVEL = { caution: ["Could cause a flag", "M12 3 22 20H2Z M12 10v4 M12 17v.5"], info: ["Good to know", "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18Z M12 11v5 M12 7.5v.5"], ok: ["Nothing found", "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18Z M8 12.5l3 3 5-6"] };
  const COMB = { none: "None", hardware: "Hum or converter", unidentified: "Unidentified", upsampler_44k1: "Stem separator or 44.1 kHz decoder", upsampler_48k: "48 kHz neural decoder", encodec_family: "EnCodec-type decoder", suno_family: "Suno- or YuE-type decoder", stretch: "Time-stretching", silent: "Silent" };
  const node = (ns, tag, attrs = {}, kids = []) => { const e = ns ? document.createElementNS(NS, tag) : document.createElement(tag); for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v); for (const c of [].concat(kids)) if (c !== null && c !== undefined) e.append(c); return e; };
  const h = (tag, attrs, kids) => node(false, tag, attrs, kids), s = (tag, attrs, kids) => node(true, tag, attrs, kids);
  const num = (v, d = 1) => v.toFixed(d).replace("-", "\u2212"), khz = v => (v / 1000).toFixed(v % 1000 ? 1 : 0), clock = t => `${Math.floor(Math.round(t) / 60)}:${String(Math.round(t) % 60).padStart(2, "0")}`;
  const icon = level => s("svg", { viewBox: "0 0 24 24", class: "icon " + level, "aria-hidden": "true" }, LEVEL[level][1].split(" M").map((d, i) => s("path", { d: (i ? "M" : "") + d })));

  function table(head, rows) { return h("table", {}, [h("thead", {}, h("tr", {}, head.map(t => h("th", { scope: "col" }, t)))), h("tbody", {}, rows.map(r => h("tr", {}, r.map(c => h("td", {}, String(c))))))]); }

  function figure(title, sub, tab) {
    const plot = h("div", { class: "plot" }), tip = h("div", { class: "tip", role: "status", hidden: "" });
    const f = h("figure", { class: "card" }, [h("figcaption", {}, [h("h3", {}, title), h("p", {}, sub)]), h("div", { class: "stage" }, [plot, tip]), tab ? h("details", { class: "twin" }, [h("summary", {}, "Show as a table"), h("div", { class: "scroll" }, tab)]) : null]);
    return { f, plot, tip };
  }
  function place(tip, stage, x, y, lines) {
    tip.replaceChildren(...lines.map(([v, l]) => h("div", {}, [h("strong", {}, v), " ", h("span", {}, l)]))); tip.hidden = false;
    const w = stage.clientWidth, t = tip.offsetWidth; tip.style.left = Math.min(w - t - 4, Math.max(4, x - t / 2)) + "px"; tip.style.top = Math.max(0, y - tip.offsetHeight - 12) + "px";
  }
  /* Redraw when the width changes, not when the height does. */
  function responsive(el, draw) { let last = 0; new ResizeObserver(() => { const w = Math.floor(el.clientWidth); if (w && w !== last) { last = w; draw(w); } }).observe(el); }

  function lineChart(o) {
    const { f, plot, tip } = figure(o.title, o.sub, o.table), H = 210, L = 44, R = 12, T = o.top ? 26 : 12, B = 38, xs = o.x, ys = o.y, lx = o.log ? Math.log : v => v;
    const [x0, x1] = o.xRange, [y0, y1] = o.yRange;
    responsive(plot, W => {
      const X = v => L + (lx(v) - lx(x0)) / (lx(x1) - lx(x0)) * (W - L - R), Y = v => T + (1 - (Math.min(y1, Math.max(y0, v)) - y0) / (y1 - y0)) * (H - T - B), kids = [];
      for (const v of o.yTicks) kids.push(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: v === o.yTicks[0] ? "axis" : "grid" }), s("text", { x: L - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, num(v, 0)));
      let edge = -1e9;
      for (const v of o.xTicks) if (X(v) - edge > 34) { edge = X(v); kids.push(s("text", { x: X(v), y: H - B + 16, class: "tick", "text-anchor": "middle" }, o.xTick(v))); }
      kids.push(s("text", { x: (L + W - R) / 2, y: H - 4, class: "tick", "text-anchor": "middle" }, o.xLabel));
      if (o.teeth && o.teeth * (W - L - R) / (x1 - x0) >= 6) for (let v = Math.ceil((x0 - (o.offset || 0)) / o.teeth) * o.teeth + (o.offset || 0); v <= x1; v += o.teeth) kids.push(s("line", { x1: X(v), x2: X(v), y1: T - 9, y2: T - 3, class: "tooth" }));
      kids.push(s("path", { class: "series", d: xs.map((v, i) => (i ? "L" : "M") + X(v).toFixed(1) + " " + Y(ys[i]).toFixed(1)).join("") }));
      for (const r of o.refs || []) {
        if (r.y !== undefined) { const left = o.point && X(o.point[0]) > W * 0.5; kids.push(s("line", { x1: L, x2: W - R, y1: Y(r.y), y2: Y(r.y), class: "ref" }), s("text", { x: left ? L + 4 : W - R, y: Y(r.y) - 6, class: "note", "text-anchor": left ? "start" : "end" }, r.text)); }
        else { const right = X(r.x) > W * 0.6; kids.push(s("line", { x1: X(r.x), x2: X(r.x), y1: T, y2: H - B, class: "ref" }), s("text", { x: X(r.x) + (right ? -6 : 6), y: T + 11, class: "note", "text-anchor": right ? "end" : "start" }, r.text)); }
      }
      if (o.point) { const [px, py, text] = o.point, right = X(px) > W * 0.6; kids.push(s("circle", { cx: X(px), cy: Y(py), r: 5, class: "dot" }), s("text", { x: X(px) + (right ? -10 : 10), y: Math.max(T + 11, Y(py) + 4), class: "note strong", "text-anchor": right ? "end" : "start" }, text)); }
      const hair = s("line", { y1: T, y2: H - B, class: "hair", visibility: "hidden" }), at = s("circle", { r: 4, class: "dot", visibility: "hidden" }); kids.push(hair, at);
      const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0", "aria-label": `${o.title}. ${o.sub}` }, kids); let cur = -1;
      const show = i => { cur = Math.max(0, Math.min(xs.length - 1, i)); const x = X(xs[cur]), y = Y(ys[cur]); for (const e of [hair, at]) e.setAttribute("visibility", "visible"); hair.setAttribute("x1", x); hair.setAttribute("x2", x); at.setAttribute("cx", x); at.setAttribute("cy", y); place(tip, plot, x, y, [[o.yText(ys[cur]), o.yName], [o.xText(xs[cur]), o.xName]]); };
      const hide = () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); at.setAttribute("visibility", "hidden"); };
      svg.addEventListener("pointermove", e => { const p = e.clientX - svg.getBoundingClientRect().left; let a = 0, b = xs.length - 1; while (b - a > 1) { const m = (a + b) >> 1; if (X(xs[m]) < p) a = m; else b = m; } show(p - X(xs[a]) < X(xs[b]) - p ? a : b); });
      svg.addEventListener("pointerleave", hide); svg.addEventListener("blur", hide); svg.addEventListener("focus", () => show(cur < 0 ? xs.length >> 1 : cur));
      svg.addEventListener("keydown", e => { const d = { ArrowLeft: -1, ArrowRight: 1, PageUp: -25, PageDown: 25 }[e.key]; if (d) { e.preventDefault(); show(cur + d); } });
      plot.replaceChildren(svg);
    });
    return f;
  }

  const BINS = [2, 4, 6, 8, 11, 15, 20], bin = v => BINS.filter(b => v >= b).length;
  function heatmap(t) {
    const names = [["decoder", "Known decoders"], ["hardware", "Hum, converter"], ["other", "Any comb"]], rows = t.rows, fmt = v => v === null ? "silent" : num(v), when = r => `${clock(r.t)}\u2013${clock(r.t + t.window_s)}`;
    const { f, plot, tip } = figure("Combs over time", `Strength every ${Math.round(t.window_s)} s, measured over the 12 s around it. It can show a section that went through a decoder. It often misses a single processed instrument inside a full mix.`, table(["Time", ...names.map(n => n[1]), "Reading"], rows.map(r => [when(r), ...names.map(n => fmt(r[n[0]])), COMB[r.label]])));
    responsive(plot, W => {
      const L = 118, R = 4, RH = 26, H = names.length * (RH + 2) + 24, cw = (W - L - R) / rows.length, gap = cw > 6 ? 2 : cw > 3 ? 1 : 0, kids = [];
      names.forEach(([key, name], j) => {
        kids.push(s("text", { x: L - 8, y: j * (RH + 2) + RH / 2 + 4, class: "tick", "text-anchor": "end" }, name));
        rows.forEach((r, i) => kids.push(s("rect", { x: L + i * cw, y: j * (RH + 2), width: Math.max(1, cw - gap), height: RH, rx: cw > 10 ? 2 : 0, class: r[key] === null ? "cell none" : "cell h" + bin(r[key]), "data-i": i, "data-j": j })));
      });
      const step = [4, 10, 20, 30, 60, 120, 300, 600].find(q => q / t.window_s * cw >= 44) || 1200, end = rows.length * t.window_s;
      for (let v = 0; v <= end; v += step) kids.push(s("text", { x: L + v / t.window_s * cw, y: H - 4, class: "tick", "text-anchor": v ? "middle" : "start" }, clock(v)));
      const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0", "aria-label": "Comb strength over time. The table below has every value." }, kids); let at = [0, 0], lit = null;
      const show = (i, j) => { i = Math.max(0, Math.min(rows.length - 1, i)); j = Math.max(0, Math.min(2, j)); at = [i, j]; if (lit) lit.classList.remove("lit"); lit = svg.querySelector(`[data-i="${i}"][data-j="${j}"]`); lit.classList.add("lit"); const r = rows[i]; place(tip, plot, L + (i + 0.5) * cw, j * (RH + 2), [[fmt(r[names[j][0]]), names[j][1]], [when(r), ""]]); };
      const hide = () => { tip.hidden = true; if (lit) lit.classList.remove("lit"); };
      svg.addEventListener("pointermove", e => { const b = svg.getBoundingClientRect(), i = Math.floor((e.clientX - b.left - L) / cw), j = Math.floor((e.clientY - b.top) / (RH + 2)); if (i >= 0 && i < rows.length && j < 3) show(i, j); else hide(); });
      svg.addEventListener("pointerleave", hide); svg.addEventListener("blur", hide); svg.addEventListener("focus", () => show(...at));
      svg.addEventListener("keydown", e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (d) { e.preventDefault(); show(at[0] + d[0], at[1] + d[1]); } });
      plot.replaceChildren(svg);
    });
    f.querySelector(".stage").after(h("div", { class: "scale" }, [h("span", {}, "weak"), ...Array.from({ length: 8 }, (_, i) => h("i", { class: "h" + i })), h("span", {}, "strong (20 or more). Ordinary music stays under 8.")]));
    return f;
  }

  const tile = (label, value, note) => h("div", { class: "tile" }, [h("dt", {}, label), h("dd", {}, [value, note ? h("small", {}, note) : null])]);
  function tiles(r) {
    const L = r.level, S = r.silence, c = r.comb;
    return h("dl", { class: "tiles" }, [tile("Loudness", L.loudness_lufs === null ? "silent" : num(L.loudness_lufs) + " LUFS"), tile("True peak", num(L.true_peak_db) + " dBTP", L.flat_tops ? `${L.flat_tops} flat tops` : "no flat tops"), tile("Peak to average", num(L.crest_db) + " dB"),
      tile("Silence", Math.round(S.share * 100) + "%", `${num(S.lead_s)} s at the start, ${num(S.trail_s)} s at the end`), tile("Highs reach", r.cutoff ? khz(r.cutoff.hz) + " kHz" : "full range", r.cutoff ? `drop of ${num(r.cutoff.drop_db, 0)} dB` : null), tile("Regular comb", c ? COMB[c.label] : "not testable", c && c.label !== "none" ? `${num(c.spacing_hz)} Hz apart, strength ${num(c.strength)}${c.channel === "side" ? " (stereo L\u2212R)" : ""}` : null)]);
  }
  const every = (a, b, d) => { const o = []; for (let v = Math.ceil(a / d) * d; v <= b + 1e-6; v += d) o.push(v); return o; };

  function charts(r) {
    const out = [], p = r.plots, c = r.comb, sp = p.spectrum, top = Math.ceil(Math.max(...sp.y) / 20) * 20, low = Math.max(-100, Math.floor(Math.min(...sp.y) / 20) * 20), end = sp.x[sp.x.length - 1], k = Math.ceil(sp.x.length / 40);
    out.push(lineChart({ title: "Average spectrum", sub: "A sudden cliff means that an encoder or a resampler removed the highs.", x: sp.x, y: sp.y, xRange: [0, end], yRange: [low, top], yTicks: every(low, top, 20), xTicks: every(0, end, end > 12000 ? 4000 : 2000), xTick: v => khz(v), xLabel: "Frequency (kHz)", yText: v => num(v) + " dB", yName: "level", xText: v => num(v / 1000, 2) + " kHz", xName: "", refs: r.cutoff ? [{ x: r.cutoff.hz, text: `cliff at ${khz(r.cutoff.hz)} kHz` }] : [],
      table: table(["Frequency (kHz)", "Level (dB)"], sp.x.map((v, i) => [num(v / 1000, 2), num(sp.y[i])]).filter((_, i) => i % k === 0)) }));
    if (!c) return out;
    const re = p.residual, named = c.label !== "none", pg = p.periodogram, hi = Math.max(12, Math.ceil(Math.max(...pg.y) / 4) * 4);
    out.push(lineChart({ title: "Peaks above the noise floor", sub: named ? `The highs, with everything smooth removed, up to 5 dB. The comb's spacing is ${num(c.spacing_hz)} Hz.` : "The highs, with everything smooth removed, up to 5 dB. A decoder would leave evenly spaced spikes.", x: re.x, y: re.y, xRange: [re.x[0], re.x[re.x.length - 1]], yRange: [0, 5], yTicks: [0, 1, 2, 3, 4, 5], xTicks: every(re.x[0], re.x[re.x.length - 1], 1000), xTick: v => khz(v), xLabel: "Frequency (kHz)", yText: v => num(v) + " dB", yName: "above the floor", xText: v => num(v / 1000, 2) + " kHz", xName: "", top: named, teeth: named ? c.spacing_hz : 0, offset: c.offset || 0,
      table: table(["Strongest peaks (kHz)", "Above the floor (dB)"], r.peaks.map(q => [num(q[0] / 1000, 3), num(q[1])])) }));
    out.push(lineChart({ title: "Which spacing repeats?", sub: "Each point asks: do peaks recur at this distance? One tall spike is a comb. A held note makes one too.", x: pg.x, y: pg.y, log: true, xRange: [40, 1300], yRange: [0, hi], yTicks: every(0, hi, hi > 20 ? 8 : 4), xTicks: [40, 60, 100, 150, 200, 300, 400, 600, 800, 1200], xTick: v => String(v), xLabel: "Spacing between peaks (Hz)", yText: v => num(v), yName: "strength", xText: v => num(v) + " Hz", xName: "apart", refs: [{ y: 8, text: "stands out: 8" }], point: c.label !== "none" ? [c.label === "unidentified" ? c.other_hz : c.spacing_hz, c.strength, `${num(c.spacing_hz)} Hz`] : null,
      table: table(["Strongest spacings (Hz)", "Strength"], r.spacings.map(q => [num(q[0], 2), num(q[1])])) }));
    if (r.timeline && r.timeline.rows.length > 1) out.push(heatmap(r.timeline));
    return out;
  }

  const list = fs => h("ul", { class: "findings" }, fs.map(f => h("li", {}, [icon(f.level), h("div", {}, [h("p", { class: "level" }, LEVEL[f.level][0]), h("h3", {}, f.title), h("p", {}, f.text)])])));
  const meta = f => [clock(f.seconds), `${num(f.sample_rate / 1000, f.sample_rate % 1000 ? 1 : 0)} kHz`, f.channels === 1 ? "mono" : f.channels === 2 ? "stereo" : f.channels + " channels", f.format].filter(Boolean).join(" \u00b7 ");

  /* One file. */
  function render(host, r) { host.append(h("article", { class: "result" }, [h("header", {}, [h("h2", {}, r.file.name), h("p", {}, meta(r.file))]), list(r.findings), tiles(r), h("div", { class: "charts" }, charts(r))])); }

  /* Many files: a table first, each file folded away and drawn when opened. */
  function renderAll(host, rs) {
    if (rs.length === 1) return render(host, rs[0]);
    const main = r => r.findings[0].level === "caution" ? r.findings.filter(f => f.level === "caution").map(f => f.title).join("; ") : "Nothing likely to cause a flag";
    host.append(h("div", { class: "card scroll" }, table(["File", "Could cause a flag", "Highs reach", "Regular comb"], rs.map(r => [r.file.name, main(r), r.cutoff ? khz(r.cutoff.hz) + " kHz" : "full range", r.comb ? COMB[r.comb.label] : "not testable"]))));
    for (const r of rs) { const d = h("details", { class: "fold" }, h("summary", {}, r.file.name)); d.addEventListener("toggle", () => { if (d.open && !d.querySelector(".result")) render(d, r); }); host.append(d); }
  }

  /* Before and after one processing step. */
  function renderCompare(host, q) {
    const a = q.before, b = q.after, row = (n, f) => [n, f(a), f(b)], has = (r, id) => r.findings.some(f => f.id === id), fresh = b.findings.filter(f => f.level !== "ok" && !has(a, f.id)), gone = a.findings.filter(f => f.level !== "ok" && !has(b, f.id));
    host.append(h("article", { class: "result" }, [h("header", {}, [h("h2", {}, "What the processing changed"), h("p", {}, `${a.file.name} \u2192 ${b.file.name}`)]), h("p", { class: "lead" }, q.summary),
      h("h3", {}, "New after processing"), fresh.length ? list(fresh) : h("p", {}, "Nothing new."), gone.length ? h("p", {}, "No longer there: " + gone.map(f => f.title).join("; ") + ".") : null,
      h("div", { class: "card scroll" }, table(["Measurement", "Before", "After"], [row("Loudness (LUFS)", r => r.level.loudness_lufs === null ? "silent" : num(r.level.loudness_lufs)), row("True peak (dBTP)", r => num(r.level.true_peak_db)), row("Peak to average (dB)", r => num(r.level.crest_db)), row("Highs reach", r => r.cutoff ? khz(r.cutoff.hz) + " kHz" : "full range"), row("Regular comb", r => r.comb ? COMB[r.comb.label] : "not testable"), row("Comb strength", r => r.comb ? num(r.comb.strength) : "")])),
      h("div", { class: "charts" }, q.added ? charts({ ...q.added, cutoff: null, timeline: null }).slice(1) : [])]));
  }
  /* Which parts of a song an open detector reacted to. Bars to the right push towards AI. */
  function effects(title, q) {
    const { f, plot } = figure(title, "How far each part moves the score, in log-odds. To the right: towards AI. To the left: towards human.", null), v = q.parts.map(p => p.effect), hi = Math.max(0.1, ...v), lo = Math.min(0, ...v), RH = 24, L = 8 + 7.2 * Math.max(...q.parts.map(p => p.name.length));
    responsive(plot, W => {
      const left = L + (lo < 0 ? 40 : 0), X = e => left + (e - lo) / (hi - lo) * (W - left - 44), H = q.parts.length * RH, kids = [];
      q.parts.forEach((p, i) => { const a = X(Math.min(0, p.effect)), b = X(Math.max(0, p.effect)), y = i * RH; kids.push(s("text", { x: L - 8, y: y + 16, class: "tick", "text-anchor": "end" }, p.name), s("rect", { x: a, y: y + 4, width: Math.max(1, b - a), height: RH - 8, rx: 2, class: p.effect > 0 ? "push" : "pull" }), s("text", { x: p.effect < 0 ? a - 6 : b + 6, y: y + 16, class: "tick", "text-anchor": p.effect < 0 ? "end" : "start" }, num(p.effect))); });
      kids.push(s("line", { x1: X(0), x2: X(0), y1: 0, y2: H, class: "axis" })); plot.replaceChildren(s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}: ` + q.parts.map(p => `${p.name} ${num(p.effect)}`).join(", ") }, kids));
    });
    return f;
  }
  function renderExplain(host, q) {
    const part = d => h("section", { class: "charts" }, [h("h3", {}, `${d.name}: ${num(d.score, 2)}${d.flagged ? ", flagged" : ""}`), ...(d.text || []).map(t => h("p", {}, t)), d.bands ? effects("By frequency", d.bands) : null, d.stems ? effects("By stem", d.stems) : null]);
    host.append(h("article", { class: "result" }, [h("header", {}, [h("h2", {}, q.file.name), h("p", {}, `Listened to ${clock(q.heard_s[0])}\u2013${clock(q.heard_s[1])}`)]), h("p", { class: "lead" }, q.summary),
      h("div", { class: "card scroll" }, table(["Open detector", "Score (flagged above 0.5)", ""], q.detectors.map(d => [d.name, num(d.score, 2), d.flagged ? "flagged" : ""]))), ...q.detectors.filter(d => d.bands).map(part)]));
  }
  /* A letter to fill in and print: everything measured, in words for a reviewer, plus the sender's own account and evidence. q = { made, result, explained }, T = the sentences. */
  let letters = 0;
  function renderAppeal(host, q, T, always = false) {
    const r = q.result, f = r.file, n = ++letters; let typed = false;
    const entry = (label, hint, long) => {                                             // a form field on screen, plain text on paper; an empty one is not printed
      const id = `appeal-${n}-${label.toLowerCase().replace(/\W+/g, "-")}`, box = h(long ? "textarea" : "input", { id, rows: long ? 5 : null, "aria-describedby": hint ? id + "-hint" : null }), text = h("div", { class: "typed" }), row = h("div", { class: "entry empty" }, [h("label", { for: id }, label), hint ? h("p", { class: "hint", id: id + "-hint" }, hint) : null, box, text]);
      box.addEventListener("input", () => { typed = true; text.textContent = box.value; row.classList.toggle("empty", !box.value.trim()); if (long) { box.style.height = "auto"; box.style.height = box.scrollHeight + 2 + "px"; } }); return row;
    };
    const items = T.items.map(([title, tip, who], i) => { const id = `appeal-${n}-item-${i}`, box = h("input", { type: "checkbox", id }), li = h("li", { class: "empty" }, [box, h("div", {}, [h("label", { for: id }, title), h("p", { class: "hint" }, `${tip} ${who}`)])]); box.addEventListener("change", () => { typed = true; li.classList.toggle("empty", !box.checked); ev.classList.toggle("empty", !items.some(k => !k.classList.contains("empty"))); }); return li; });
    const ev = h("section", { class: "empty" }, [h("h3", {}, T.evidence), h("p", { class: "hint" }, T.evidence_help), h("ul", { class: "ticks" }, items)]), x = q.explained, flags = x ? x.detectors.filter(d => d.flagged) : [];
    const facts = [["Name", f.name], ["Length and format", meta(f)], q.sha256 ? [T.fingerprint, h("span", {}, [h("code", {}, q.sha256), h("small", {}, T.fingerprint_note)])] : null, ["Measured", `${new Date(q.made + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })}, with WhyFlagged ${T.version}`]].filter(Boolean);
    const print = h("button", { type: "button", class: "primary" }, "Print or save as PDF"), paper = h("div", { class: "paper" }, [
      h("header", {}, [h("h2", {}, T.title), h("p", {}, T.intro)]),
      h("section", { class: "entries" }, T.fields.map(([label, hint]) => entry(label, hint))), h("section", {}, entry(T.account[0], T.account[1], true)), ev,
      h("section", {}, [h("h3", {}, T.file), h("dl", { class: "facts" }, facts.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]))]),
      h("section", {}, [h("h3", {}, T.measured), h("p", {}, T.measured_note), h("ul", { class: "said" }, r.findings.map(g => h("li", {}, [h("b", {}, g.title + ". "), T.review[g.id]])))]),
      x ? h("section", {}, [h("h3", {}, T.open), h("p", {}, `${flags.length} of ${x.detectors.length} flagged this song. ${T.open_note}`), h("ul", { class: "said" }, x.detectors.map(d => h("li", {}, [h("b", {}, `${d.name}: ${num(d.score, 2)}${d.flagged ? ", flagged" : ""}. `), d.flagged && d.bands && d.bands.clear ? `It reacted most to ${d.bands.top.join(" and ")}.` : "", d.flagged && d.stems && d.stems.clear ? ` The stem it reacted to most: ${d.stems.top.join(" and ")}.` : ""])))]) : null,
      h("section", {}, [h("h3", {}, T.background), h("ul", { class: "said" }, T.background_items.map(t => h("li", {}, t)))]), h("p", { class: "limits" }, T.limits)]);
    const el = h("article", { class: "appeal" + (always ? " printing" : "") }, [h("aside", { class: "notes" }, [h("h3", {}, T.before), h("p", { class: "hint" }, T.before_note), h("ul", { class: "said" }, T.before_items.map(([a, b]) => h("li", {}, [h("b", {}, a + " "), b]))), h("p", { class: "hint" }, T.sources)]), paper, print]);
    print.addEventListener("click", () => { el.classList.add("printing"); addEventListener("afterprint", () => { typed = false; if (!always) el.classList.remove("printing"); }, { once: true }); window.print(); });
    addEventListener("beforeunload", e => { if (typed && el.isConnected) e.preventDefault(); }); host.append(el); return el;
  }
  root.WhyFlagged = Object.assign(root.WhyFlagged || {}, { render, renderAll, renderCompare, renderExplain, renderAppeal });
})(window);
