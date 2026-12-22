"""Question 2: score before/after pairs you supply, e.g. Splice originals and their Variations.

    data/splice/original/kick_loop.wav   data/splice/variation/kick_loop.wav     (same file name = one pair)
    python src/pairs.py data/splice/original data/splice/variation
Any sample rate or channel count works; both files get the study's standard format before scoring.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, pathlib, numpy as np, pandas as pd, librosa
import detectors as D, material as M, analyse as A


def score(path):
    x = librosa.load(path, sr=M.SR, mono=True)[0]
    x = np.pad(x, (0, max(0, int(0.5 * M.SR) - len(x)))); short = len(x) < 5 * M.SR
    if short: x = np.tile(x, int(np.ceil(5 * M.SR / len(x))))        # one-shots and short loops are looped to 5 s
    x = M.normalise(x); m16, _ = D.to_sonics_format(x); r = dict(looped=short)
    for d in ("spec_a5", "spec_g5"):
        p = D.spec_scores(d, m16, "mps"); r[d + "_mean"], r[d + "_max"] = float(p.mean()), float(p.max())
    r["fourier_codec"] = D.fourier_score("fourier_codec", D.fingerprint(x, *D.BANDS["fourier_codec"])[0])
    r["fourier_sonics"] = D.fourier_score("fourier_sonics", D.fingerprint(m16, *D.BANDS["fourier_sonics"])[0])
    return r


if __name__ == "__main__":
    a, b = map(pathlib.Path, sys.argv[1:3])
    names = sorted({p.name for p in a.iterdir()} & {p.name for p in b.iterdir()} - {".DS_Store"})
    if not names: sys.exit("no matching file names in the two folders")
    rows = [dict(item=n, side=s, **score(d / n)) for n in names for s, d in (("before", a), ("after", b))]
    df = pd.DataFrame(rows); df.to_csv(M.ROOT / "results" / "scores_pairs.csv", index=False)
    rng = np.random.default_rng(M.SEED); out = []
    for col in [c for c in df if c.startswith(("spec", "fourier"))]:
        w = df.pivot(index="item", columns="side", values=col)
        out.append(dict(detector=col, **A.compare(w.after.values, w.before.values, 0.5, rng)))
    out = pd.DataFrame(out); out.to_csv(M.ROOT / "results" / "summary_pairs.csv", index=False)
    print(out.to_string(index=False, float_format="%.3f"))
