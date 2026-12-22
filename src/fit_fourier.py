"""Fit the two Fourier detectors (logistic regression on fingerprints) and test them on held-out songs."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import material as M

if __name__ != "__main__": raise ImportError("run this as a script: it refits and overwrites results/models")

out = M.ROOT / "results" / "models"; out.mkdir(parents=True, exist_ok=True)
rep = []


def fit(name, X, y, tests):
    m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X, y)
    np.savez(out / f"{name}.npz", w=m.coef_[0], b=m.intercept_[0])
    for label, Xt, yt in tests:
        p = m.predict_proba(Xt)[:, 1]
        rep.append(dict(detector=name, test=label, n=len(p), flagged=float((p > 0.5).mean()), expected="AI" if yt else "human", median_p=float(np.median(p))))


d = np.load(M.DATA / "fp" / "codec_songs.npz"); X, meta = d["X"], d["meta"]
tr = meta[:, 0] == "train"
fit("fourier_codec", X[tr], meta[tr, 2] != "real", [(f"{k} (held-out FMA)", X[~tr & (meta[:, 2] == k)], k != "real") for k in ("real", "encodec")])

F, S = np.load(M.DATA / "fp" / "train.npz"), pd.read_csv(M.ROOT / "results" / "scores_train.csv")
for name in ("fourier_sonics", "fourier_sonics_nomp3"):
    tests = []
    for which in ("controls", "controls30"):
        C, c = np.load(M.DATA / "fp" / f"{which}.npz"), pd.read_csv(M.ROOT / "results" / f"scores_{which}.csv")
        groups = c.set + np.where(c.algorithm.notna(), ":" + c.algorithm.fillna(""), "")
        tests += [(f"{g} {which}", C[name][(groups == g).values], g.startswith("ai")) for g in sorted(groups.unique())]
        # the format check: a detector fitted on MP3-matched audio, shown audio that skipped the MP3 step
        if name == "fourier_sonics":
            tests += [(f"{g} {which}, no MP3 step", C["fourier_sonics_nomp3"][(groups == g).values], False) for g in sorted(groups.unique()) if g.startswith("human")]
    fit(name, F[name], S.set == "ai_sonics", tests)

r = pd.DataFrame(rep); r.to_csv(M.ROOT / "results" / "fourier_heldout.csv", index=False)
print(r.to_string(index=False, float_format="%.3f"))
