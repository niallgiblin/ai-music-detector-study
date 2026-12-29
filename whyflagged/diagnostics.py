"""The measurements. Plain signal processing: no trained weights, no network access.

web/forensics.js is a line-by-line port. tests/test_whyflagged.py checks that both give the same numbers, so change them together.
"""
import functools, json, pathlib, shutil, subprocess
import numpy as np
from scipy import ndimage, signal

SR, N, HOP = 44100, 1 << 14, 1 << 13
BAND = (5000.0, 16000.0)                 # where decoder combs stand clear of the music; validated in the study
MIN_TOP = 9000.0                         # with less than 4 kHz of band left there are too few teeth to count
WINDOW_S = 4.0

# ---------- reading files ----------


def load(path):
    """-> samples (n, channels) float32, sample rate, format name. Anything libsndfile cannot read goes through ffmpeg."""
    import soundfile as sf
    path = pathlib.Path(path)
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return x, sr, sf.info(path).format
    except sf.LibsndfileError:
        if not path.is_file(): raise ValueError("no such file") from None
        if not shutil.which("ffmpeg"): raise ValueError("this format needs ffmpeg, which is not installed") from None
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels,codec_name", "-of", "json", str(path)], capture_output=True, text=True); s = json.loads(p.stdout or "{}").get("streams")
        if p.returncode or not s: raise ValueError("not an audio file that libsndfile or ffmpeg can read") from None
        codec, sr, ch = s[0]["codec_name"], s[0]["sample_rate"], s[0]["channels"]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, "<f4").reshape(-1, int(ch)), int(sr), codec.upper()


# ---------- level, clipping, silence ----------


def biquad(b, a, x): return signal.lfilter(b, a, x, axis=0)


def k_weighting(sr):
    """The two filters of ITU-R BS.1770, computed for any sample rate."""
    out = []
    for kind, g, q, fc in (("shelf", 3.999843853973347, 0.7071752369554196, 1681.974450955533), ("high", 0.0, 0.5003270373238773, 38.13547087602444)):
        k = np.tan(np.pi * fc / sr); a0 = 1 + k / q + k * k; a = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
        if kind == "shelf":
            vh = 10 ** (g / 20); vb = vh ** 0.4996667741545416
            b = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
        else: b = [1.0, -2.0, 1.0]
        out.append((b, a))
    return out


def loudness(x, sr):
    """Integrated loudness in LUFS: 400 ms blocks, 75% overlap, both gates. None if the file is silent or under 0.4 s."""
    y = x.astype(np.float64)
    for b, a in k_weighting(sr): y = biquad(b, a, y)
    e = np.r_[0.0, np.cumsum((y ** 2).sum(1))]; w = int(round(.4 * sr)); h = int(round(.1 * sr))
    if len(x) < w: return None
    i = np.arange(0, len(x) - w + 1, h); p = (e[i + w] - e[i]) / w; p = p[p > 10 ** ((-70 + .691) / 10)]
    if not len(p): return None
    p = p[p > p.mean() * .1]
    return float(-.691 + 10 * np.log10(p.mean()))


@functools.lru_cache(1)
def _oversampler():
    n = np.arange(-24, 24) + .5
    return np.stack([(lambda t: np.sinc(t) * np.i0(6 * np.sqrt(np.clip(1 - (t / 24.5) ** 2, 0, 1))) / np.i0(6))(n + p / 4 - .375) for p in range(4)])     # 4 phases, 48 taps


def true_peak(x):
    """Peak of the 4x oversampled signal, linear. Only the surroundings of loud samples are computed; the rest cannot win."""
    best = float(np.abs(x).max(initial=0.0))
    if best == 0: return 0.0
    for c in x.T:
        i = np.flatnonzero(np.abs(c) > .5 * best)
        i = np.unique(np.clip(np.r_[i - 1, i], 0, len(c) - 1)); p = np.pad(c.astype(np.float64), 24)
        for k in range(0, len(i), 200000):
            s = p[i[k:k + 200000, None] + np.arange(1, 49)]
            best = max(best, float(np.abs(s @ _oversampler().T).max()))
    return best


def flat_tops(x):
    """Runs of three or more equal samples at the file's ceiling: the mark of clipping. Returns their number."""
    n = 0
    for c in x.T:
        top = np.abs(c).max(initial=0.0)
        if top < .25: continue
        hit = np.abs(c) >= top * .9995; run = np.diff(np.r_[0, np.convolve(hit, np.ones(3), "valid") >= 3, 0].astype(int)); n += int((run == 1).sum())
    return n


db = lambda v: float(20 * np.log10(max(v, 1e-9)))


def level(x, sr):
    peak = float(np.abs(x).max(initial=0.0)); rms = float(np.sqrt((x.astype(np.float64) ** 2).mean())) if len(x) else 0.0; tops = flat_tops(x)
    return dict(sample_peak_db=db(peak), true_peak_db=db(true_peak(x)), loudness_lufs=loudness(x, sr), crest_db=db(peak) - db(rms), flat_tops=tops, flat_tops_per_min=tops / max(1e-9, len(x) / sr / 60))


def silence(x, sr):
    """Silence at the start, at the end, and in total: 50 ms blocks whose peak is below -70 dBFS."""
    w = int(.05 * sr); m = len(x) // w
    if not m: return dict(lead_s=0.0, trail_s=0.0, share=0.0)
    quiet = np.abs(x[: m * w]).max(1).reshape(m, w).max(1) < 10 ** (-70 / 20)
    if quiet.all(): return dict(lead_s=len(x) / sr, trail_s=len(x) / sr, share=1.0)
    return dict(lead_s=float(quiet.argmin() * .05), trail_s=float(quiet[::-1].argmin() * .05), share=float(quiet.mean()))


# ---------- spectrum ----------


def spectra(mono):
    """dB power of every frame, (frames, bins). Silent frames are left out unless nothing else is there."""
    x = mono if len(mono) >= N else np.pad(mono, (0, N - len(mono))); w = signal.get_window("hann", N).astype(np.float32); f = np.lib.stride_tricks.sliding_window_view(x, N)[::HOP]
    out = np.empty((len(f), N // 2 + 1), np.float32)
    for i in range(0, len(f), 64): out[i:i + 64] = 10 * np.log10(np.clip(np.abs(np.fft.rfft(f[i:i + 64] * w)) ** 2, 1e-10, 1e6))
    return out


def cutoff(avg, sr):
    """The steepest drop in the average spectrum that never recovers: where an encoder or a resampler cut the highs. None if there is none."""
    f = np.arange(len(avg)) * sr / N; w = int(round(400 / (sr / N))); gap = int(round(150 / (sr / N))); c = np.r_[0.0, np.cumsum(avg.astype(np.float64))]
    lo = int(np.searchsorted(f, 3000)); k = np.arange(lo, len(avg) - w - gap)
    if not len(k): return None
    below, above = (c[k - gap] - c[k - gap - w]) / w, (c[k + gap + w] - c[k + gap]) / w; drop = below - above
    top = np.maximum.accumulate(ndimage.uniform_filter1d(avg, w, mode="nearest")[::-1])[::-1]        # loudest thing left above each frequency
    drop = np.where(top[np.minimum(k + gap + w, len(avg) - 1)] <= above + 6, drop, 0); j = int(drop.argmax())
    return dict(hz=float(f[k[j]]), drop_db=float(drop[j])) if drop[j] >= 30 and f[k[j]] < .47 * sr else None       # guitar cabinets drop 14-23 dB, encoders 42-82; every converter rolls off just below half the sample rate


CAUSES = ((7000, 7700, "a 16 kHz MP3 at a low bitrate"), (7700, 8200, "a 16 kHz sample rate"), (10600, 11700, "a 64 kbps MP3 or a 22 kHz sample rate"), (11700, 12200, "a 24 kHz sample rate"),
          (14800, 16300, "a 96-112 kbps MP3 or a streaming rip"), (16300, 17200, "a 128 kbps MP3 or AAC"), (17200, 18200, "a 160 kbps MP3"), (18200, 19300, "a 192 kbps MP3"), (19300, 21000, "a 256-320 kbps MP3, or Opus"))        # measured on LAME, ffmpeg AAC and libopus


def cause(hz): return next((t for a, b, t in CAUSES if a <= hz < b), "a low-pass filter or a lossy encoder")


def residual(avg, top=BAND[1]):
    """What sticks out of the lower envelope between 5 kHz and `top`. -> values capped at 5 dB, first bin"""
    a = int(np.floor(BAND[0] / (SR / N))) + 1; b = int(np.ceil(min(top, BAND[1]) / (SR / N))); c = avg[a:b].astype(np.float64)
    env = ndimage.uniform_filter1d(ndimage.minimum_filter1d(c, 11, mode="nearest"), 11, mode="nearest")
    return np.clip(c - np.maximum(env, -45.0), 0, 5), a


# ---------- which process left the comb ----------

DECODERS = {"EnCodec family": (150.0, 600.0, 1200.0, 400.0, 75.0),                                   # 48, 32 and 24 kHz models: sample rate / stride products
            "44.1 kHz power-of-two upsampler": (44100 / 1024, 44100 / 512, 44100 / 256, 44100 / 64),       # HTDemucs; DAC and vocoders with a hop of 512, such as BigVGAN
            "48 kHz power-of-two upsampler": (48000 / 1024, 48000 / 512, 48000 / 256, 48000 / 128),        # 48 kHz codecs/vocoders (DAC/BigVGAN 48k, Vocos 24k hop-256, Udio stereo side)
            "Suno": (200.0,)}                                                                        # measured on Suno v4.5-v5.5 songs; its model is not public. YuE songs carry the same comb (Stage G). Half of its teeth are also EnCodec's 400 Hz
LABELS = {"EnCodec family": "encodec_family", "44.1 kHz power-of-two upsampler": "upsampler_44k1", "48 kHz power-of-two upsampler": "upsampler_48k", "Suno": "suno_family"}
HARDWARE = {"60 Hz mains": ((120.0, 60.0), (60.0, 0.0)), "50 Hz mains": ((100.0, 50.0), (50.0, 0.0)), "converter clock": ((500.0, 0.0), (1000.0, 0.0))}          # (spacing, offset)
DRIFT = 1 + np.arange(-6, 7) * 3.3e-4            # the mains, and a recorder's clock, are off by up to 0.2%
T_DECODER, T_HARDWARE, T_OTHER, T_WINDOW = 7.0, 6.0, 8.0, 6.0             # T_WINDOW: decoder threshold in the timeline
HALF, MID_SHARE = .6, .75                                                     # time-stretching (Stage I): half-way teeth against all teeth; Udio's comb is weaker than this in L+R, compared with L-R
SHARE = {"EnCodec family": .55, "44.1 kHz power-of-two upsampler": .85, "48 kHz power-of-two upsampler": .85, "Suno": .85, "hardware": .75}         # least share of the strongest comb in the file
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


class Combs:
    """Tooth positions for a band that starts at bin `a` and has `n` bins."""
    def __init__(self, a, n, lo=40.0, hi=1300.0):
        self.df = SR / N; self.a, self.n = a, n; self.fmax = (a + n - 1) * self.df; m = int(np.ceil(np.log(hi / lo) / (self.df / BAND[1] * 1.6)))
        self.grids = lo * (hi / lo) ** (np.arange(m) / (m - 1)); t = [self.teeth(s) for s in self.grids]
        self.count = np.array([len(q) for q in t]); self.flat = np.concatenate(t); self.at = np.r_[0, np.cumsum(self.count)[:-1]]; self.shared = {}
        for s in (s for ss in DECODERS.values() for s in ss):
            q = self.teeth(s); near = np.unique(np.r_[q - 1, q, q + 1])
            for l in (l for ls in HARDWARE.values() for l in ls):
                h = self.teeth(*l); self.shared[s, l] = (np.isin(q, np.r_[h - 1, h, h + 1]).mean() if len(q) else 0.0, h[~np.isin(h, near)])

    def teeth(self, step, offset=0.0):
        f0 = self.a * self.df; f = np.arange(np.ceil((f0 - offset) / step), np.floor((self.fmax - offset) / step) + 1) * step + offset
        return np.clip(np.floor((f - f0) / self.df + .5).astype(int), 0, self.n - 1)


@functools.lru_cache(8)
def combs(a, n): return Combs(a, n)


def strength(r, t): return float(r[t].mean() * np.sqrt(len(t))) if len(t) >= 4 else 0.0


def shape(r, c):
    """How strong the 43.07 and 46.88 Hz combs are, and how much of each lies half-way between its teeth."""
    out = {}
    for sr, name in ((44100, "44.1 kHz power-of-two upsampler"), (48000, "48 kHz power-of-two upsampler")): s = sr / 1024; t, h = c.teeth(s), c.teeth(s, s / 2); out[name] = (strength(r, t), float(r[h].mean() / max(r[t].mean(), .05)) if len(t) and len(h) else 0.0)
    return out


def note_name(f):
    m = 69 + 12 * np.log2(f / 440.0); k = int(np.floor(m + .5)); return f"{NOTES[k % 12]}{k // 12 - 1}", int(np.floor(100 * (m - k) + .5))


def comb_scores(res, a, full=True):
    """Standardise the residual, then measure every comb. Strength is about 0-5 on ordinary music."""
    c = combs(a, len(res)); x = ndimage.maximum_filter1d(res, 3, mode="nearest"); r = x - ndimage.median_filter(x, 151, mode="nearest"); r = np.clip(r / (r.std() + 1e-3), -3, 4); dec = (0.0, "", 0.0, 0.0)
    curve = np.where(c.count >= 4, np.add.reduceat(r[c.flat], c.at) / np.sqrt(np.maximum(c.count, 1)), 0.0); k = int(curve.argmax())
    for name, steps in DECODERS.items():
        for s in steps:
            t = c.teeth(s); z_raw = strength(r, t); z = z_raw
            for overlap, rest in (c.shared[s, l] for ls in HARDWARE.values() for l in ls):          # hum that reaches these teeth: count only what exceeds its other teeth
                if overlap >= .3 and len(rest) >= 8 and strength(r, rest) >= 3.5: z = min(z, float((r[t].mean() - max(0.0, r[rest].mean())) * np.sqrt(len(t))))
            z_share = z_raw if name == "Suno" else z                                                # 200 Hz shares teeth with 50/60 Hz: do not let mild subharmonic subtraction reject 200 Hz against its own unpenalised peak
            if z > dec[0] and (name != "Suno" or z_share >= SHARE[name] * curve[k]): dec = (z, name, s, z_share)          # a 200 Hz comb must not hide an EnCodec one it overlaps
    hw = max((strength(r, c.teeth(l[0] * q, l[1] * q)), name, l[0], l[1]) for name, ls in HARDWARE.items() for l in ls for q in DRIFT)
    return dict(decoder=dec, hardware=hw, other=(float(curve[k]), "", float(c.grids[k])), shape=shape(r, c), curve=(c.grids, curve) if full else None)


def attribute(s, t_decoder=T_DECODER, side=False):
    """Name the source of a comb, or say that it cannot be named. A real decoder's spacing is close to the strongest comb there is. A held chord
    also puts energy on decoder teeth, but its own comb is then clearly stronger: that is what SHARE catches.
    `side`: this is L-R, and L+R has too little of the 48 kHz comb for time-stretching."""
    d, h, o = s["decoder"], s["hardware"], s["other"]; d_share = d[3] if len(d) > 3 else d[0]
    half = s["shape"].get(d[1], (0.0, 0.0))[1]
    if d[0] >= t_decoder and d_share >= SHARE[d[1]] * o[0]:
        label, hz, z, detail = LABELS[d[1]], d[2], d[0], d[1]
        if half >= HALF and not (side and d[1].startswith("48")): label, hz, detail = "stretch", (44100 if d[1].startswith("44") else 48000) / 2048, "time-stretching"
    elif h[0] >= T_HARDWARE and h[0] >= SHARE["hardware"] * o[0]: label, hz, z, detail = "hardware", h[2], h[0], h[1]
    elif o[0] >= T_OTHER: label, hz, z, detail = "unidentified", o[2], o[0], "near %s (%+d cents)" % note_name(o[2])
    else: label, hz, z, detail = "none", 0.0, o[0], ""
    return dict(label=label, spacing_hz=hz, offset=h[3] if label == "hardware" else 0.0, strength=z, detail=detail, z_decoder=d[0], z_hardware=h[0], z_other=o[0], other_hz=o[2])


def to_analysis_rate(x, sr):
    m = x.mean(1).astype(np.float64)
    if sr != SR: g = int(np.gcd(sr, SR)); m = signal.resample_poly(m, SR // g, sr // g)
    return m


def measure(x, sr):
    """Everything except the wording. x: (n, channels)."""
    x = np.asarray(x, np.float32); x = x[:, None] if x.ndim == 1 else x; out = dict(level=level(x, sr), silence=silence(x, sr)); lufs = out["level"]["loudness_lufs"]
    gain = 10 ** ((-14 - lufs) / 20) if lufs is not None else 1.0                                      # the study's loudness, so that the -45 dB floor means the same thing
    P = spectra((x.mean(1) * gain).astype(np.float32)); loud = P.max(1) > -60; avg = P[loud].mean(0) if loud.any() else P.mean(0); cut = out["cutoff"] = cutoff(avg, sr)
    out["spectrum"] = dict(df=sr / N, db=avg)
    if sr != SR: P = spectra((to_analysis_rate(x, sr) * gain).astype(np.float32)); loud = P.max(1) > -60; avg = P[loud].mean(0) if loud.any() else P.mean(0)
    top = min(BAND[1], (cut["hz"] if cut else sr / 2) - 300)
    if top < MIN_TOP or lufs is None: out.update(comb=None, residual=None, periodogram=None, timeline=None); return out
    res, a = residual(avg, top); s = comb_scores(res, a); comb = dict(attribute(s), band=[BAND[0], top], channel="mid")
    if x.shape[1] >= 2 and comb["label"] not in LABELS.values():                                       # mono sum cancels stereo-difference combs (e.g. Udio 46.875 Hz in L-R)
        side = (x[:, 0] - x[:, 1])[:, None]; ls = loudness(side, sr) if float(np.abs(side).max(initial=0.0)) > 1e-4 else None
        if ls is not None:
            gs = 10 ** ((-14 - ls) / 20); Ps = spectra((to_analysis_rate(side, sr) * gs).astype(np.float32)); louds = Ps.max(1) > -60
            avgs = Ps[louds].mean(0) if louds.any() else Ps.mean(0); res_s, a_s = residual(avgs, top); s_s = comb_scores(res_s, a_s); up = "48 kHz power-of-two upsampler"; udio = s["shape"][up][0] < MID_SHARE * s_s["shape"][up][0]; cs = attribute(s_s, side=udio)
            if cs["label"] in LABELS.values() and (comb["label"] != "stretch" or udio and cs["label"] == LABELS[up]): comb, res, a, s, P = dict(cs, band=[BAND[0], top], channel="side"), res_s, a_s, s_s, Ps
    out["comb"] = comb; out["residual"] = dict(f0=a * SR / N, df=SR / N, db=res); out["periodogram"] = dict(hz=s["curve"][0], z=s["curve"][1])
    out["timeline"] = timeline(P, top, comb["channel"] == "side"); return out


def timeline(P, top, side=False):
    """The comb test every 4 s, each time on the 12 s around that point: one 4 s window alone is too noisy to reach a verdict. Its own reading (`own`) is kept to find the edges."""
    w = int(round(WINDOW_S * SR / HOP)); parts = []
    for i in range(0, max(1, len(P) - w + 1), w): p = P[i:i + w]; ok = p.max(1) > -60; parts.append((p[ok].sum(0, dtype=np.float64), int(ok.sum())))
    rows = []
    for k, (_, n) in enumerate(parts):
        t = k * w * HOP / SR
        if n < w // 2: rows.append(dict(t=t, own=None, decoder=None, hardware=None, other=None, label="silent")); continue
        near = parts[max(0, k - 1):k + 2]; q = comb_scores(*residual(sum(s for s, _ in near) / sum(m for _, m in near), top), full=False); own = comb_scores(*residual(parts[k][0] / n, top), full=False)["decoder"][0]
        rows.append(dict(t=t, own=own, decoder=q["decoder"][0], hardware=q["hardware"][0], other=q["other"][0], label=attribute(q, T_WINDOW, side)["label"]))
    return dict(window_s=w * HOP / SR, rows=rows)


# ---------- small enough to print and plot ----------


def thin(x, y, m, how):
    """At most m points: the mean of each bucket, or its highest point at the place where it is."""
    n = len(y); w = max(1, int(np.ceil(n / m))); X, Y = [], []
    for i in range(0, n, w):
        k = i + int(np.argmax(y[i:i + w])); X.append(float(x[i:i + w].mean() if how == "mean" else x[k])); Y.append(float(y[i:i + w].mean() if how == "mean" else y[k]))
    return dict(x=[round(v, 3) for v in X], y=[round(v, 2) for v in Y])


def tops(x, y, m, apart):
    """The m highest points, none closer to a higher one than `apart` (as a share of x)."""
    out = []
    for i in np.argsort(-y, kind="stable"):
        if all(abs(x[i] - q[0]) > apart * q[0] for q in out): out.append((float(x[i]), float(y[i])))
        if len(out) == m: break
    return out


def summarise(m):
    """measure() without the long arrays: what the JSON and HTML reports carry."""
    axis = lambda q: q.get("f0", 0.0) + q["df"] * np.arange(len(q["db"])); s, r, p = m["spectrum"], m["residual"], m["periodogram"]; out = {k: m[k] for k in ("level", "silence", "cutoff", "comb", "timeline")}
    out["plots"] = dict(spectrum=thin(axis(s), s["db"], 480, "mean"), residual=r and thin(axis(r), r["db"], 820, "max"), periodogram=p and thin(p["hz"], p["z"], 700, "max"))
    out["peaks"] = tops(axis(r), r["db"], 15, .002) if r else []; out["spacings"] = tops(p["hz"], p["z"], 12, .01) if p else []; return out
