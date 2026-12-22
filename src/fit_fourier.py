"""Fit the two Fourier detectors (grouped-CV regularised logistic regression on fingerprints) and test them on held-out songs."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import material as M

if __name__ != "__main__": raise ImportError("run this as a script: it refits and overwrites results/models")

out = M.ROOT / "results" / "models"; out.mkdir(parents=True, exist_ok=True)
rep = []
CS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def fit(name, X, y, groups, tests):
    """Select C by 5-fold CV grouped by song ID (so 30 s and 120 s excerpts of one song stay in the same fold)."""
    gkf = GroupKFold(n_splits=5)
    best_c, best_auc = 1.0, -1.0
    for c_val in CS:
        aucs = []
        for tr_idx, va_idx in gkf.split(X, y, groups):
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000).fit(X[tr_idx], y[tr_idx])
            aucs.append(roc_auc_score(y[va_idx], clf.predict_proba(X[va_idx])[:, 1]))
        mean_auc = float(np.mean(aucs))
        if mean_auc > best_auc + 1e-5:
            best_auc, best_c = mean_auc, c_val
    m = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000).fit(X, y)
    np.savez(out / f"{name}.npz", w=m.coef_[0], b=m.intercept_[0], C=best_c, cv_auc=best_auc)
    print(f"FIT {name}: selected C={best_c} (grouped 5-fold CV AUC={best_auc:.4f}, p={X.shape[1]}, n={len(X)})", flush=True)
    for label, Xt, yt in tests:
        p = m.predict_proba(Xt)[:, 1]
        rep.append(dict(detector=name, C=best_c, test=label, n=len(p), flagged=float((p > 0.5).mean()), expected="AI" if yt else "human", median_p=float(np.median(p))))


d = np.load(M.DATA / "fp" / "codec_songs.npz"); X, meta = d["X"], d["meta"]
tr = meta[:, 0] == "train"
fit("fourier_codec", X[tr], meta[tr, 2] != "real", meta[tr, 1],
    [(f"{k} (held-out FMA)", X[~tr & (meta[:, 2] == k)], k != "real") for k in ("real", "encodec")])

F, S = np.load(M.DATA / "fp" / "train.npz"), pd.read_csv(M.ROOT / "results" / "scores_train.csv")
train_groups = (S.set.astype(str) + ":" + S.item.astype(str)).values
for name in ("fourier_sonics", "fourier_sonics_nomp3"):
    tests = []
    for which in ("controls", "controls30"):
        C, c = np.load(M.DATA / "fp" / f"{which}.npz"), pd.read_csv(M.ROOT / "results" / f"scores_{which}.csv")
        groups = c.set + np.where(c.algorithm.notna(), ":" + c.algorithm.fillna(""), "")
        tests += [(f"{g} {which}", C[name][(groups == g).values], g.startswith("ai")) for g in sorted(groups.unique())]
        # the format check: a detector fitted on MP3-matched audio, shown audio that skipped the MP3 step
        if name == "fourier_sonics":
            tests += [(f"{g} {which}, no MP3 step", C["fourier_sonics_nomp3"][(groups == g).values], False) for g in sorted(groups.unique()) if g.startswith("human")]
    fit(name, F[name], (S.set == "ai_sonics").values, train_groups, tests)

r = pd.DataFrame(rep); r.to_csv(M.ROOT / "results" / "fourier_heldout.csv", index=False)
print(r.to_string(index=False, float_format="%.3f"))
