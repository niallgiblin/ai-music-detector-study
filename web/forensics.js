/* WhyFlagged measurements in the browser. A port of whyflagged/diagnostics.py: tests/test_whyflagged.py compares the two, so change them together.
   No network access, no trained weights. Works in a page (window.WhyFlagged) and in Node (require). */
(function (root) {
  "use strict";
  const SR = 44100, N = 16384, HOP = 8192, BAND = [5000, 16000], MIN_TOP = 9000, WINDOW_S = 4;
  const DECODERS = { "EnCodec family": [150, 600, 1200, 400, 75], "44.1 kHz power-of-two upsampler": [44100 / 1024, 44100 / 512, 44100 / 256, 44100 / 64], Suno: [200] };
  const LABELS = { "EnCodec family": "encodec_family", "44.1 kHz power-of-two upsampler": "upsampler_44k1", Suno: "suno_family" };
  const HARDWARE = { "60 Hz mains": [[120, 60], [60, 0]], "50 Hz mains": [[100, 50], [50, 0]], "converter clock": [[500, 0], [1000, 0]] };
  const DRIFT = Array.from({ length: 13 }, (_, i) => 1 + (i - 6) * 3.3e-4), T_DECODER = 7, T_HARDWARE = 6, T_OTHER = 8, T_WINDOW = 6, SHARE = { "EnCodec family": 0.55, "44.1 kHz power-of-two upsampler": 0.85, Suno: 0.85, hardware: 0.75 };
  const NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const CAUSES = [[7000, 7700, "a 16 kHz MP3 at a low bitrate"], [7700, 8200, "a 16 kHz sample rate"], [10600, 11700, "a 64 kbps MP3 or a 22 kHz sample rate"], [11700, 12200, "a 24 kHz sample rate"],
    [14800, 16300, "a 96-112 kbps MP3 or a streaming rip"], [16300, 17200, "a 128 kbps MP3 or AAC"], [17200, 18200, "a 160 kbps MP3"], [18200, 19300, "a 192 kbps MP3"], [19300, 21000, "a 256-320 kbps MP3, or Opus"]];
  const cause = hz => (CAUSES.find(c => c[0] <= hz && hz < c[1]) || [0, 0, "a low-pass filter or a lossy encoder"])[2];
  const db = v => 20 * Math.log10(Math.max(v, 1e-9));
  const range = n => Array.from({ length: n }, (_, i) => i);
  const pause = () => new Promise(r => setTimeout(r, 0));

  // ---------- level, clipping, silence ----------
  function kWeighting(sr) {
    return [["shelf", 3.999843853973347, 0.7071752369554196, 1681.974450955533], ["high", 0, 0.5003270373238773, 38.13547087602444]].map(([kind, g, q, fc]) => {
      const k = Math.tan(Math.PI * fc / sr), a0 = 1 + k / q + k * k, a = [2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0];
      if (kind === "high") return { b: [1, -2, 1], a };
      const vh = 10 ** (g / 20), vb = vh ** 0.4996667741545416;
      return { b: [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0], a };
    });
  }

  function loudness(ch, sr) {
    const n = ch[0].length, w = Math.round(0.4 * sr), h = Math.round(0.1 * sr), e = new Float64Array(n + 1);
    if (n < w) return null;
    for (const x of ch) {
      const st = kWeighting(sr).map(f => ({ ...f, z1: 0, z2: 0 }));
      for (let i = 0; i < n; i++) {
        let v = x[i];
        for (const f of st) { const y = f.b[0] * v + f.z1; f.z1 = f.b[1] * v - f.a[0] * y + f.z2; f.z2 = f.b[2] * v - f.a[1] * y; v = y; }
        e[i + 1] += v * v;
      }
    }
    for (let i = 0; i < n; i++) e[i + 1] += e[i];
    let p = [];
    for (let i = 0; i + w <= n; i += h) p.push((e[i + w] - e[i]) / w);
    p = p.filter(v => v > 10 ** ((-70 + 0.691) / 10));
    if (!p.length) return null;
    const mean = q => q.reduce((s, v) => s + v, 0) / q.length, gate = mean(p) * 0.1;
    return -0.691 + 10 * Math.log10(mean(p.filter(v => v > gate)));
  }

  const i0 = x => { let s = 1, t = 1; for (let k = 1; k < 40; k++) { t *= (x / 2 / k) ** 2; s += t; } return s; };
  const sinc = t => t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
  const OVER = range(4).map(p => range(48).map(k => { const t = k - 24 + 0.5 + p / 4 - 0.375; return sinc(t) * i0(6 * Math.sqrt(Math.max(0, 1 - (t / 24.5) ** 2))) / i0(6); }));

  function truePeak(ch, best) {
    if (best === 0) return 0;
    for (const c of ch) {
      const n = c.length, limit = 0.5 * best; let last = -1;
      for (let j = 0; j < n; j++) {
        if (Math.abs(c[j]) <= limit) continue;
        for (const i of [j - 1, j]) {
          if (i <= last || i < 0) continue;
          last = i;
          for (const taps of OVER) { let s = 0; for (let k = 0; k < 48; k++) { const q = i - 23 + k; if (q >= 0 && q < n) s += c[q] * taps[k]; } if (Math.abs(s) > best) best = Math.abs(s); }
        }
      }
    }
    return best;
  }

  function level(ch, sr) {
    const n = ch[0].length; let peak = 0, sum = 0, tops = 0;
    for (const c of ch) {
      let top = 0;
      for (let i = 0; i < n; i++) { const v = Math.abs(c[i]); if (v > top) top = v; sum += c[i] * c[i]; }
      if (top > peak) peak = top;
      if (top < 0.25) continue;
      for (let i = 0, run = 0; i < n; i++) { run = Math.abs(c[i]) >= top * 0.9995 ? run + 1 : 0; if (run === 3) tops++; }
    }
    const rms = Math.sqrt(sum / (n * ch.length));
    return { sample_peak_db: db(peak), true_peak_db: db(truePeak(ch, peak)), loudness_lufs: loudness(ch, sr), crest_db: db(peak) - db(rms), flat_tops: tops, flat_tops_per_min: tops / Math.max(1e-9, n / sr / 60) };
  }

  function silence(ch, sr) {
    const w = Math.floor(0.05 * sr), n = ch[0].length, m = Math.floor(n / w), quiet = [], limit = 10 ** (-70 / 20);
    if (!m) return { lead_s: 0, trail_s: 0, share: 0 };
    for (let b = 0; b < m; b++) { let p = 0; for (const c of ch) for (let i = b * w; i < (b + 1) * w; i++) p = Math.max(p, Math.abs(c[i])); quiet.push(p < limit); }
    const total = quiet.filter(Boolean).length;
    if (total === m) return { lead_s: n / sr, trail_s: n / sr, share: 1 };
    return { lead_s: quiet.indexOf(false) * 0.05, trail_s: (m - 1 - quiet.lastIndexOf(false)) * 0.05, share: total / m };
  }

  // ---------- spectrum ----------
  const COS = new Float64Array(N / 2), SIN = new Float64Array(N / 2), WIN = new Float64Array(N), REV = new Uint32Array(N);
  for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / N); SIN[i] = -Math.sin(2 * Math.PI * i / N); }
  for (let i = 0; i < N; i++) { WIN[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N); let r = 0; for (let b = 0; b < 14; b++) if (i & (1 << b)) r |= 1 << (13 - b); REV[i] = r; }

  function fft(re, im) {
    for (let i = 0; i < N; i++) { const j = REV[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let half = 1, step = N / 2; half < N; half *= 2, step /= 2)
      for (let a = 0; a < N; a += 2 * half)
        for (let k = 0, w = 0; k < half; k++, w += step) {
          const i = a + k, j = i + half, xr = re[j] * COS[w] - im[j] * SIN[w], xi = re[j] * SIN[w] + im[j] * COS[w];
          re[j] = re[i] - xr; im[j] = im[i] - xi; re[i] += xr; im[i] += xi;
        }
  }

  /* dB power of every frame. Two real frames share one complex transform. */
  async function spectra(x, gain, progress) {
    const n = Math.max(1, Math.floor((x.length - N) / HOP) + 1), out = [], re = new Float64Array(N), im = new Float64Array(N), H = N / 2;
    const dbp = p => 10 * Math.log10(Math.min(1e6, Math.max(1e-10, p)));
    for (let f = 0; f < n; f += 2) {
      const a = f * HOP, b = a + HOP, two = f + 1 < n;
      for (let i = 0; i < N; i++) { re[i] = (a + i < x.length ? x[a + i] : 0) * gain * WIN[i]; im[i] = two ? x[b + i] * gain * WIN[i] : 0; }
      fft(re, im);
      const A = new Float32Array(H + 1), B = two ? new Float32Array(H + 1) : null;
      for (let k = 0; k <= H; k++) {
        const j = (N - k) % N, ar = (re[k] + re[j]) / 2, ai = (im[k] - im[j]) / 2, br = (im[k] + im[j]) / 2, bi = (re[j] - re[k]) / 2;
        A[k] = dbp(ar * ar + ai * ai); if (two) B[k] = dbp(br * br + bi * bi);
      }
      out.push(A); if (two) out.push(B);
      if (f % 48 === 0) { if (progress) progress(f / n); await pause(); }
    }
    return out;
  }
  const loudFrames = P => { const q = P.filter(p => { for (const v of p) if (v > -60) return true; return false; }); return q.length ? q : P; };
  function average(P) { const s = new Float64Array(P[0].length); for (const p of P) for (let i = 0; i < s.length; i++) s[i] += p[i]; return s.map(v => v / P.length); }

  // sliding filters with the edge value repeated, windows placed as scipy.ndimage places them
  function slide(x, w, how) {
    const n = x.length, left = w >> 1, at = i => x[Math.min(n - 1, Math.max(0, i))], y = new Float64Array(n);
    if (how === "mean") { let s = 0; for (let i = -left; i < w - left; i++) s += at(i); for (let i = 0; i < n; i++) { y[i] = s / w; s += at(i + w - left) - at(i - left); } return y; }
    if (how === "median") {
      const q = []; const find = v => { let a = 0, b = q.length; while (a < b) { const m = (a + b) >> 1; if (q[m] < v) a = m + 1; else b = m; } return a; };
      for (let i = -left; i < w - left; i++) { const v = at(i); q.splice(find(v), 0, v); }
      for (let i = 0; i < n; i++) { y[i] = q[w >> 1]; q.splice(find(at(i - left)), 1); const v = at(i + w - left); q.splice(find(v), 0, v); }
      return y;
    }
    const f = how === "min" ? Math.min : Math.max;
    for (let i = 0; i < n; i++) { let v = at(i - left); for (let k = 1; k < w; k++) v = f(v, at(i - left + k)); y[i] = v; }
    return y;
  }

  function cutoff(avg, sr) {
    const df = sr / N, w = Math.round(400 / df), gap = Math.round(150 / df), n = avg.length, c = new Float64Array(n + 1), top = slide(avg, w, "mean");
    for (let i = 0; i < n; i++) c[i + 1] = c[i] + avg[i];
    for (let i = n - 2; i >= 0; i--) top[i] = Math.max(top[i], top[i + 1]);
    let best = 0, at = 0;
    for (let k = Math.ceil(3000 / df); k < n - w - gap; k++) {
      const below = (c[k - gap] - c[k - gap - w]) / w, above = (c[k + gap + w] - c[k + gap]) / w;
      if (below - above > best && top[Math.min(k + gap + w, n - 1)] <= above + 6) { best = below - above; at = k; }
    }
    return best >= 30 && at * df < 0.47 * sr ? { hz: at * df, drop_db: best } : null;
  }

  function residual(avg, top) {
    const df = SR / N, a = Math.floor(BAND[0] / df) + 1, b = Math.ceil(Math.min(top, BAND[1]) / df), c = Float64Array.from(avg.slice(a, b)), env = slide(slide(c, 11, "min"), 11, "mean");
    return { a, res: c.map((v, i) => Math.min(5, Math.max(0, v - Math.max(env[i], -45)))) };
  }

  // ---------- which process left the comb ----------
  const plans = new Map();
  function combs(a, n) {
    const key = a + ":" + n; if (plans.has(key)) return plans.get(key);
    const df = SR / N, f0 = a * df, fmax = (a + n - 1) * df, lo = 40, hi = 1300, m = Math.ceil(Math.log(hi / lo) / (df / BAND[1] * 1.6));
    const teeth = (step, offset = 0) => {
      const t = [], last = Math.floor((fmax - offset) / step);
      for (let k = Math.ceil((f0 - offset) / step); k <= last; k++) t.push(Math.min(n - 1, Math.max(0, Math.floor((k * step + offset - f0) / df + 0.5))));
      return t;
    };
    const grids = Float64Array.from(range(m), i => lo * (hi / lo) ** (i / (m - 1))), all = Array.from(grids, s => Int32Array.from(teeth(s))), shared = new Map(), near = t => new Set(t.flatMap(v => [v - 1, v, v + 1]));
    for (const s of Object.values(DECODERS).flat()) for (const l of Object.values(HARDWARE).flat()) {
      const q = teeth(s), h = teeth(...l), H = near(h), Q = near(q);
      shared.set(s + "|" + l, [q.length ? q.filter(v => H.has(v)).length / q.length : 0, h.filter(v => !Q.has(v))]);
    }
    const p = { teeth, grids, all, shared }; plans.set(key, p); return p;
  }
  const meanAt = (r, t) => { let s = 0; for (const i of t) s += r[i]; return s / t.length; };
  const strength = (r, t) => t.length >= 4 ? meanAt(r, t) * Math.sqrt(t.length) : 0;

  function combScores(res, a) {
    const n = res.length, c = combs(a, n), x = slide(res, 3, "max"), med = slide(x, 151, "median"); let r = x.map((v, i) => v - med[i]);
    const mean = r.reduce((s, v) => s + v, 0) / n, sd = Math.sqrt(r.reduce((s, v) => s + (v - mean) ** 2, 0) / n); r = r.map(v => Math.min(4, Math.max(-3, v / (sd + 1e-3))));
    let dec = [0, "", 0], hw = [-Infinity, "", 0], best = 0; const z = new Float64Array(c.grids.length);
    for (let g = 0; g < z.length; g++) { z[g] = strength(r, c.all[g]); if (z[g] > z[best]) best = g; }
    for (const [name, steps] of Object.entries(DECODERS)) for (const s of steps) {
      const t = c.teeth(s); let v = strength(r, t);
      for (const l of Object.values(HARDWARE).flat()) {
        const [overlap, rest] = c.shared.get(s + "|" + l);
        if (overlap >= 0.3 && rest.length >= 8 && strength(r, rest) >= 3.5) v = Math.min(v, (meanAt(r, t) - Math.max(0, meanAt(r, rest))) * Math.sqrt(t.length));
      }
      if (v > dec[0] && (name !== "Suno" || v >= SHARE[name] * z[best])) dec = [v, name, s];          // a 200 Hz comb must not hide an EnCodec one it overlaps
    }
    for (const [name, ls] of Object.entries(HARDWARE)) for (const l of ls) for (const q of DRIFT) { const v = strength(r, c.teeth(l[0] * q, l[1] * q)); if (v > hw[0]) hw = [v, name, l[0], l[1]]; }
    return { decoder: dec, hardware: hw, other: [z[best], "", c.grids[best]], curve: { hz: c.grids, z } };
  }

  function noteName(f) { const m = 69 + 12 * Math.log2(f / 440), k = Math.floor(m + 0.5), c = Math.floor(100 * (m - k) + 0.5); return `near ${NOTES[((k % 12) + 12) % 12]}${Math.floor(k / 12) - 1} (${c < 0 ? "-" : "+"}${Math.abs(c)} cents)`; }

  function attribute(s, tDecoder = T_DECODER) {
    const d = s.decoder, h = s.hardware, o = s.other; let q;
    if (d[0] >= tDecoder && d[0] >= SHARE[d[1]] * o[0]) q = [LABELS[d[1]], d[2], d[0], d[1]];
    else if (h[0] >= T_HARDWARE && h[0] >= SHARE.hardware * o[0]) q = ["hardware", h[2], h[0], h[1]];
    else if (o[0] >= T_OTHER) q = ["unidentified", o[2], o[0], noteName(o[2])];
    else q = ["none", 0, o[0], ""];
    return { label: q[0], spacing_hz: q[1], offset: q[0] === "hardware" ? h[3] : 0, strength: q[2], detail: q[3], z_decoder: d[0], z_hardware: h[0], z_other: o[0], other_hz: o[2] };
  }

  /* Windowed-sinc resampler, so that the result does not depend on the browser's own. */
  function resample(x, from, to) {
    if (from === to) return x;
    const cut = Math.min(1, to / from), half = Math.ceil(24 / cut), T = 512, table = new Float64Array(half * T + 2), n = Math.ceil(x.length * to / from), y = new Float64Array(n);
    for (let i = 0; i < table.length; i++) { const t = i / T; table[i] = cut * sinc(cut * t) * i0(9 * Math.sqrt(Math.max(0, 1 - (t / half) ** 2))) / i0(9); }
    for (let i = 0; i < n; i++) {
      const p = i * from / to, a = Math.max(0, Math.ceil(p - half)), b = Math.min(x.length - 1, Math.floor(p + half)); let s = 0;
      for (let k = a; k <= b; k++) { const q = Math.abs(p - k) * T, j = q | 0; s += x[k] * (table[j] + (table[j + 1] - table[j]) * (q - j)); }
      y[i] = s;
    }
    return y;
  }

  /* channels: array of Float32Array at rate sr. progress(0..1) is optional. */
  async function measure(channels, sr, progress = () => {}) {
    const n = channels[0].length, out = { level: level(channels, sr), silence: silence(channels, sr) }, lufs = out.level.loudness_lufs, gain = lufs === null ? 1 : 10 ** ((-14 - lufs) / 20), mono = new Float64Array(n);
    for (const c of channels) for (let i = 0; i < n; i++) mono[i] += c[i] / channels.length;
    await pause();
    const same = sr === SR; let P = await spectra(mono, gain, p => progress(p * (same ? 0.8 : 0.4))), avg = average(loudFrames(P));
    const cut = out.cutoff = cutoff(avg, sr); out.spectrum = { df: sr / N, db: avg };
    if (!same) { P = await spectra(resample(mono, sr, SR), gain, p => progress(0.4 + p * 0.4)); avg = average(loudFrames(P)); }
    const top = Math.min(BAND[1], (cut ? cut.hz : sr / 2) - 300);
    if (top < MIN_TOP || lufs === null) return Object.assign(out, { comb: null, residual: null, periodogram: null, timeline: null });
    const { res, a } = residual(avg, top), s = combScores(res, a), w = Math.round(WINDOW_S * SR / HOP), rows = [];
    Object.assign(out, { comb: { ...attribute(s), band: [BAND[0], top] }, residual: { f0: a * SR / N, df: SR / N, db: res }, periodogram: s.curve });
    // the comb test every 4 s, each time on the 12 s around that point: one 4 s window alone is too noisy to reach a verdict
    const parts = [];
    for (let i = 0; i < Math.max(1, P.length - w + 1); i += w) {
      const p = P.slice(i, i + w).filter(q => { for (const v of q) if (v > -60) return true; return false; }), sum = new Float64Array(P[0].length);
      for (const q of p) for (let j = 0; j < sum.length; j++) sum[j] += q[j];
      parts.push([sum, p.length]);
    }
    for (let k = 0; k < parts.length; k++) {
      const t = k * w * HOP / SR;
      if (parts[k][1] < (w >> 1)) { rows.push({ t, own: null, decoder: null, hardware: null, other: null, label: "silent" }); continue; }
      const near = parts.slice(Math.max(0, k - 1), k + 2), m = near.reduce((c, q) => c + q[1], 0), r = residual(near[0][0].map((_, j) => near.reduce((c, q) => c + q[0][j], 0) / m), top), q = combScores(r.res, r.a);
      rows.push({ t, own: (o => combScores(o.res, o.a).decoder[0])(residual(parts[k][0].map(v => v / parts[k][1]), top)), decoder: q.decoder[0], hardware: q.hardware[0], other: q.other[0], label: attribute(q, T_WINDOW).label });
      if (k % 4 === 0) { progress(0.8 + 0.2 * k / parts.length); await pause(); }
    }
    out.timeline = { window_s: w * HOP / SR, rows }; progress(1); return out;
  }

  /* The sample rate in the file's own header, so that the browser can decode without resampling. null if unknown. */
  function headerRate(buf) {
    const d = new DataView(buf), n = buf.byteLength, tag = (i, s) => i + s.length <= n && [...s].every((c, k) => d.getUint8(i + k) === c.charCodeAt(0));
    if (tag(0, "RIFF") && tag(8, "WAVE")) { for (let i = 12; i + 16 <= n;) { if (tag(i, "fmt ")) return d.getUint32(i + 12, true); const s = d.getUint32(i + 4, true); i += 8 + s + (s & 1); } return null; }
    if (tag(0, "fLaC") && n > 22) return (d.getUint8(18) << 12) | (d.getUint8(19) << 4) | (d.getUint8(20) >> 4);
    if (tag(0, "OggS") && n > 64) { for (let i = 26; i < Math.min(n - 20, 400); i++) { if (tag(i, "\x01vorbis")) return d.getUint32(i + 12, true); if (tag(i, "OpusHead")) return 48000; } return null; }
    let i = 0;
    if (tag(0, "ID3")) i = 10 + ((d.getUint8(6) & 127) << 21 | (d.getUint8(7) & 127) << 14 | (d.getUint8(8) & 127) << 7 | (d.getUint8(9) & 127));
    for (const end = Math.min(n - 4, i + 65536); i < end; i++) {
      const h = d.getUint32(i); if ((h >>> 21) !== 0x7ff) continue;
      const v = (h >>> 19) & 3, layer = (h >>> 17) & 3, rate = (h >>> 10) & 3, bits = (h >>> 12) & 15;
      if (v !== 1 && layer === 1 && rate !== 3 && bits !== 0 && bits !== 15) return [44100, 48000, 32000][rate] / (v === 3 ? 1 : v === 2 ? 2 : 4);
    }
    return null;
  }

  // ---------- small enough to print and plot ----------
  function thin(x, y, m, how) {
    const n = y.length, w = Math.max(1, Math.ceil(n / m)), out = { x: [], y: [] };
    for (let i = 0; i < n; i += w) {
      const e = Math.min(n, i + w); let k = i, a = 0, b = 0;
      for (let j = i; j < e; j++) { if (y[j] > y[k]) k = j; a += x[j]; b += y[j]; }
      out.x.push(how === "mean" ? a / (e - i) : x[k]); out.y.push(how === "mean" ? b / (e - i) : y[k]);
    }
    return out;
  }
  function tops(x, y, m, apart) {
    const out = [];
    for (const i of range(y.length).sort((a, b) => y[b] - y[a] || a - b)) { if (out.every(q => Math.abs(x[i] - q[0]) > apart * q[0])) out.push([x[i], y[i]]); if (out.length === m) break; }
    return out;
  }
  function summarise(m) {
    const axis = q => Array.from(q.db, (_, i) => (q.f0 || 0) + q.df * i), { level, silence, cutoff, comb, timeline, spectrum: s, residual: r, periodogram: p } = m;
    return { level, silence, cutoff, comb, timeline, plots: { spectrum: thin(axis(s), s.db, 480, "mean"), residual: r && thin(axis(r), r.db, 820, "max"), periodogram: p && thin(p.hz, p.z, 700, "max") }, peaks: r ? tops(axis(r), r.db, 15, 0.002) : [], spacings: p ? tops(p.hz, p.z, 12, 0.01) : [] };
  }

  const api = { measure, summarise, cause, headerRate, SR, N };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.WhyFlagged = Object.assign(root.WhyFlagged || {}, api);
})(typeof window !== "undefined" ? window : globalThis);
