"""Is there a general NAM signature? Fit NAM-vs-amp on one capture, test on another. Clips are split too: no clip is in both fit and test. Diagonal = same capture."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import material as M
s = pd.read_csv(M.ROOT / "results/scores_clips.csv"); f = np.load(M.DATA / "fp/clips.npz")["fourier_codec"]; X = {c: f[s[s.cond == c].sort_values("item").index] for c in s.cond.unique()}
n = 240; fold = np.random.default_rng(0).permutation(n) % 5; rows = []; S = {}
for tr in M.TONES:
    for k in range(5):
        a, b = X[f"nam_{tr}"][fold != k], X[f"conv_{tr}"][fold != k]; m = LogisticRegression(C=1.0, max_iter=300).fit(np.r_[a, b], np.r_[np.ones(len(a)), np.zeros(len(b))])
        for te in M.TONES:
            for side in ("nam", "conv"): S.setdefault((tr, te, side), np.zeros(n))[fold == k] = m.decision_function(X[f"{side}_{te}"][fold == k])
for tr in M.TONES:
    for te in M.TONES:
        a, b = S[tr, te, "nam"], S[tr, te, "conv"]; w = (a > b).astype(float); bs = np.random.default_rng(1).choice(w, (4000, n)).mean(1)
        rows.append(dict(fitted_on=tr, tested_on=te, auc=roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[a, b]), pairs_right=w.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results/check_nam_transfer.csv", index=False); print(r.to_string(index=False, float_format="%.3f"))
