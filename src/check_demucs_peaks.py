"""Does HTDemucs leave peaks at the frequencies its strides predict (multiples of 44100/4^k), even though no detector flags it?
Contrast = mean fingerprint change (separated - true) on the predicted grid minus the change in the bins around it. EnCodec on guitar is the positive check (grid 48000 or 24000 / stride products)."""
import numpy as np, pandas as pd
import material as M, detectors as D
fx = D.fingerprint(np.random.default_rng(0).normal(size=M.SR * 2).astype(np.float32), *D.BANDS["fourier_codec"])[1]; rng = np.random.default_rng(0)


def contrast(diff, step, phase=0.0):
    """Per item: peak change within 1 bin of the grid (k * step + phase), minus the same statistic on 200 randomly shifted grids."""
    df = fx[1] - fx[0]; ks = np.arange(np.ceil((fx[0] - phase) / step), (fx[-1] - phase) // step + 1) * step + phase
    at = lambda off: np.array([diff[:, max(0, i - 1): i + 2].max(1) for i in np.clip(np.round((ks + off - fx[0]) / df).astype(int), 0, len(fx) - 1)]).mean(0)
    real = at(0); null = np.array([at(o).mean() for o in rng.uniform(.1, .9, 200) * step]); return real.mean(), null.mean(), null.std(), (null >= real.mean()).mean(), len(ks)


rows = []
s, f = pd.read_csv(M.ROOT / "results/scores_demucs.csv"), np.load(M.DATA / "fp/demucs.npz")["fourier_codec"]
for a, b in (("sep_vocals", "true_vocals"), ("sep_novocals", "true_novocals"), ("sep_resum", "true_mix")):
    ia, ib = (s[s.cond == c].reset_index().set_index("item")["index"] for c in (a, b)); it = ia.index.intersection(ib.index); d = f[ia[it]] - f[ib[it]]
    for st in (44100 / 4, 44100 / 16, 44100 / 64, 44100 / 256): rows.append((a, round(st, 1), *contrast(d, st)))
s, f = pd.read_csv(M.ROOT / "results/scores_clips.csv"), np.load(M.DATA / "fp/clips.npz")["fourier_codec"]; g = lambda c: f[s[s.cond == c].sort_values("item").index]
for name, a, b in (("encodec guitar", "codec_encodec", "conv_crunch"), ("NAM crunch", "nam_crunch", "conv_crunch"), ("NAM high", "nam_high", "conv_high"), ("NAM clean", "nam_clean", "conv_clean")):
    for st in (600.0, 1200.0, 2400.0): rows.append((name, st, *contrast(g(a) - g(b), st)))
# Hardware recording comb check on dry EGDB DI itself (60 Hz odd mains harmonics = 120k + 60 Hz, plus 2 kHz USB clock lines)
di_fp = g("di")
rows.append(("EGDB dry DI (60 Hz odd mains harmonics, 120k+60 Hz)", 120.0, *contrast(di_fp, 120.0, phase=60.0)))
rows.append(("EGDB dry DI (2 kHz USB clock harmonics)", 2000.0, *contrast(di_fp, 2000.0, phase=0.0)))
r = pd.DataFrame(rows, columns=["test", "grid_hz", "on_grid", "random_grid", "random_sd", "p_random", "n_lines"]); r["z"] = (r.on_grid - r.random_grid) / r.random_sd
r.to_csv(M.ROOT / "results/check_demucs_peaks.csv", index=False); print("bin width %.2f Hz" % (fx[1] - fx[0])); print(r.to_string(index=False, float_format="%.3f"))
