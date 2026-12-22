"""Which process left a regular comb in the residual spectrum? Second version of Stage A's attribution.

The first version (cepstral.attribute_spectrum) took the strongest of 12,000+ spacings and called whatever was not on a short list of hum
frequencies "neural". On human audio that is mostly wrong: sustained synth notes are exact harmonic combs (277.18 Hz is C#4), and hum shows up at every
multiple of 60 Hz. This version turns the question round. It tests the few spacings that known decoders must leave, asks whether hum alone could explain
them, and calls every other comb "unidentified".

Thresholds were set on FMA train songs and odd-numbered EGDB clips. python src/attribution.py scores the rest: results/stage_a_attribution_v2.csv
"""
import functools
import numpy as np
from scipy import ndimage

DECODERS = {"EnCodec family": (150.0, 600.0, 1200.0, 400.0, 75.0),                  # 48, 32 and 24 kHz models: sample rate / stride products
            "44.1 kHz power-of-two upsampler": (44100 / 1024, 44100 / 256, 44100 / 64)}    # HTDemucs, but also DAC and 512-hop vocoders: same grid
HARDWARE = {"60 Hz mains": ((120.0, 60.0), (60.0, 0.0)), "50 Hz mains": ((100.0, 50.0), (50.0, 0.0)), "converter clock": ((500.0, 0.0), (1000.0, 0.0))}   # (spacing, offset)
T_DECODER, T_HARDWARE, T_OTHER = 7.0, 6.0, 8.0
LABELS = ("none", "hardware", "unidentified", "upsampler_44k1", "encodec_family")
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


class Combs:
    """Tooth positions for one frequency axis."""
    def __init__(self, f0, df, n, lo=40.0, hi=1300.0):
        self.f0, self.df, self.n, self.fmax = f0, df, n, f0 + df * (n - 1)
        self.grids = np.geomspace(lo, hi, int(np.ceil(np.log(hi / lo) / (df / self.fmax * 1.6)))); by = {}
        for j, s in enumerate(self.grids): t = self.teeth(s); by.setdefault(len(t), []).append((j, t))
        self.plan = [(np.array([j for j, _ in v]), np.stack([t for _, t in v])) for v in by.values()]
        self.shared = {}
        for s in (s for ss in DECODERS.values() for s in ss):
            t = self.teeth(s); near = np.unique(np.r_[t - 1, t, t + 1])
            for l in (l for ls in HARDWARE.values() for l in ls):
                h = self.teeth(*l); overlap = np.isin(t, np.r_[h - 1, h, h + 1]).mean() if len(t) else 0.0
                self.shared[s, l] = (overlap, h[~np.isin(h, near)])

    def teeth(self, step, offset=0.0):
        f = np.arange(np.ceil((self.f0 - offset) / step), (self.fmax - offset) // step + 1) * step + offset
        return np.clip(np.round((f - self.f0) / self.df).astype(int), 0, self.n - 1)


@functools.lru_cache(4)
def combs(f0, df, n): return Combs(f0, df, n)


def strength(r, t): return float(r[t].mean() * np.sqrt(len(t))) if len(t) >= 4 else 0.0


def note_name(f):
    m = 69 + 12 * np.log2(f / 440.0); k = int(round(m)); return f"{NOTES[k % 12]}{k // 12 - 1}", 100 * (m - k)


def attribute(fp, freqs):
    """fp: residual spectrum over `freqs` (5-16 kHz). Returns label, spacing in Hz and the three strengths."""
    c = combs(round(float(freqs[0]), 4), round(float(freqs[1] - freqs[0]), 6), len(freqs))
    x = ndimage.maximum_filter1d(np.asarray(fp, np.float32), 3); r = x - ndimage.median_filter(x, 151); r = np.clip(r / (r.std() + 1e-3), -3, 4)
    dec = ("", 0.0, 0.0)
    for name, steps in DECODERS.items():
        for s in steps:
            t = c.teeth(s); z = strength(r, t)
            for overlap, rest in (c.shared[s, l] for ls in HARDWARE.values() for l in ls):    # hum that reaches these teeth: count only what exceeds its other teeth
                if overlap >= .3 and len(rest) >= 8 and strength(r, rest) >= 3.5: z = min(z, float((r[t].mean() - max(0.0, r[rest].mean())) * np.sqrt(len(t))))
            if z > dec[1]: dec = (name, z, s)
    hw = max((strength(r, c.teeth(*l)), name, l[0]) for name, ls in HARDWARE.items() for l in ls)
    z = np.zeros(len(c.grids))
    for js, ix in c.plan: z[js] = r[ix].mean(1) * np.sqrt(ix.shape[1])
    k = int(z.argmax()); other = (float(z[k]), float(c.grids[k]))
    if dec[1] >= T_DECODER: label, hz, detail = ("encodec_family" if dec[0].startswith("EnCodec") else "upsampler_44k1"), dec[2], dec[0]
    elif hw[0] >= T_HARDWARE: label, hz, detail = "hardware", hw[2], hw[1]
    elif other[0] >= T_OTHER: label, hz, detail = "unidentified", other[1], "near %s (%+.0f cents)" % note_name(other[1])
    else: label, hz, detail = "none", 0.0, ""
    return dict(label=label, spacing_hz=hz, detail=detail, z_decoder=dec[1], z_hardware=hw[0], z_other=other[0], other_hz=other[1])


if __name__ == "__main__":
    import pandas as pd, material as M, detectors as D
    _, f = D.fingerprint(np.zeros(2 * M.SR, np.float32), *D.BANDS["fourier_codec"]); T = M.ROOT / "results"
    d = np.load(M.DATA / "fp/codec_songs.npz"); X, m = d["X"], d["meta"]; te = m[:, 0] == "test"
    s = pd.read_csv(T / "scores_clips.csv"); Xc = np.load(M.DATA / "fp/clips.npz")["fourier_codec"]; even = (s["item"] % 2 == 0).values
    sd = pd.read_csv(T / "scores_demucs.csv"); Xd = np.load(M.DATA / "fp/demucs.npz")["fourier_codec"]; sg = pd.read_csv(T / "scores_gen.csv"); Xg = np.load(M.DATA / "fp/gen.npz")["fourier_codec"]
    sets = [("FMA human songs", "human", X[te & (m[:, 2] == "real")]), ("MUSDB human mixes", "human", Xd[(sd.cond == "true_mix").values]), ("MUSDB human vocals", "human", Xd[(sd.cond == "true_vocals").values])]
    sets += [(n, "human", Xc[(s.cond == c).values & even]) for n, c in (("Dry DI guitar", "di"), ("Conventional amp, crunch", "conv_crunch"), ("NAM copy, crunch", "nam_crunch"), ("Conventional amp, high gain", "conv_high"), ("NAM copy, high gain", "nam_high"))]
    sets += [("FMA through EnCodec 48k", "encodec_family", X[te & (m[:, 2] == "encodec")]), ("Guitar through EnCodec 48k", "encodec_family", Xc[(s.cond == "codec_encodec").values & even]),
             ("MusicGen guitar", "encodec_family", Xg[(sg.cond == "generated").values]), ("HTDemucs vocals", "upsampler_44k1", Xd[(sd.cond == "sep_vocals").values]), ("HTDemucs backing", "upsampler_44k1", Xd[(sd.cond == "sep_novocals").values])]
    rows = []
    for name, truth, x in sets:
        p = [attribute(q, f) for q in x]; r = {k: np.mean([a["label"] == k for a in p]) for k in LABELS}
        rows.append(dict(population=name, truth=truth, n=len(x), **r, called_decoder=r["upsampler_44k1"] + r["encodec_family"], right=r[truth] if truth in r else 1 - r["upsampler_44k1"] - r["encodec_family"]))
    r = pd.DataFrame(rows); r.to_csv(T / "stage_a_attribution_v2.csv", index=False); print(r.to_string(index=False, float_format="%.3f"))
