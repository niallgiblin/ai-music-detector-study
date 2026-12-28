/* From measurements to sentences. A port of whyflagged/findings.py. */
(function (root) {
  "use strict";
  const node = typeof module !== "undefined" && module.exports, T = node ? require("./texts.js") : WHYFLAGGED_TEXTS, cause = node ? require("./forensics.js").cause : root.WhyFlagged.cause;
  const clock = s => `${Math.floor(Math.round(s) / 60)}:${String(Math.round(s) % 60).padStart(2, "0")}`;
  const fill = (id, v = {}) => { const [level, title, text] = T[id], f = s => s.replace(/\{(\w+)\}/g, (_, k) => v[k]); return { id, level, title: f(title), text: f(text) }; };
  const isDecoder = l => ["encodec_family", "upsampler_44k1", "upsampler_48k", "suno_family"].includes(l);

  /* Stretches of three or more neighbouring windows with a decoder comb. Empty unless the rest of the song is clearly without it. */
  function spans(timeline) {
    if (!timeline) return [];
    const rows = timeline.rows.filter(r => r.label !== "silent"), rest = rows.filter(r => !isDecoder(r.label)).map(r => r.decoder).sort((a, b) => a - b), out = []; let stray = 0;
    if (!rest.length || rest.length < rows.length / 3 || rest[rest.length >> 1] >= 4) return [];
    for (let i = 0; i < rows.length;) {
      let j = i; while (j < rows.length && isDecoder(rows[j].label)) j++;
      if (j - i >= 3) {                                                  // each reading covers 12 s, so the ends reach too far: trim them by the 4 s reading
        let a = i, b = j - 1; while (a < b && rows[a].own < 3) a++; while (b > a && rows[b].own < 3) b--;
        out.push([rows[a].t, rows[b].t + timeline.window_s]);
      } else stray += j - i;
      i = Math.max(j, i + 1);
    }
    return stray <= 1 ? out : [];
  }

  function findings(m, file) {
    const out = [], c = m.comb, L = m.level, S = m.silence, sr = file.sample_rate, parts = spans(m.timeline);
    if (!c) out.push(fill("comb_untestable")); else if (!(parts.length && c.label === "none")) out.push(fill("comb_" + c.label, { hz: +c.spacing_hz.toFixed(1), detail: c.detail }));
    if (parts.length) out.push(fill("section", { spans: parts.map(p => `${clock(p[0])}-${clock(p[1])}`).join(", ") }));
    if (sr < 32000) out.push(fill("rate_low", { khz: +(sr / 1000).toFixed(1), half: +(sr / 2000).toFixed(1) }));
    if (m.cutoff) out.push(fill(m.cutoff.hz < 14800 ? "cutoff_low" : "cutoff_high", { khz: (m.cutoff.hz / 1000).toFixed(1), cause: cause(m.cutoff.hz) }));
    if (S.share >= 0.15 || S.lead_s >= 5 || S.trail_s >= 5) out.push(fill("silence", { percent: Math.round(100 * S.share) }));
    if (file.seconds < 120) out.push(fill("short"));
    if (L.flat_tops_per_min >= 10) out.push(fill("clipping", { count: L.flat_tops }));
    else if (L.true_peak_db >= 0.1) out.push(fill("overs", { peak: "+" + L.true_peak_db.toFixed(1) }));
    const rank = { caution: 0, info: 1, ok: 2 }; return out.map((f, i) => [f, i]).sort((a, b) => rank[a[0].level] - rank[b[0].level] || a[1] - b[1]).map(q => q[0]);
  }
  const api = { findings, spans, clock };
  if (node) module.exports = api; else Object.assign(root.WhyFlagged, api);
})(typeof window !== "undefined" ? window : globalThis);
