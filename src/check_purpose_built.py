"""Could a Fourier detector fitted for the job spot NAM, HTDemucs or EnCodec? Grouped 5-fold CV: all versions of one clip/song stay in one fold."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import material as M
rows = []


def test(name, a, b, items, seed=0):
    items = np.asarray(items); u = np.random.default_rng(seed).permutation(np.unique(items)); fold = {k: i % 5 for i, k in enumerate(u)}; f = np.array([fold[k] for k in items]); sa, sb = np.zeros(len(a)), np.zeros(len(b))
    for k in range(5):
        tr, te = f != k, f == k; m = LogisticRegression(C=1.0, max_iter=300).fit(np.r_[a[tr], b[tr]], np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]); sa[te], sb[te] = m.decision_function(a[te]), m.decision_function(b[te])
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]; auc = roc_auc_score(y, np.r_[sa, sb]); rng = np.random.default_rng(1); g = pd.DataFrame(dict(i=items, w=(sa > sb).astype(float))).groupby("i").w.mean().values; bs = [rng.choice(g, len(g)).mean() for _ in range(4000)]
    rows.append(dict(test=name, pairs=len(a), auc=auc, pairs_right=(sa > sb).mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), new_flagged=(sa > 0).mean(), control_flagged=(sb > 0).mean())); print(rows[-1], flush=True)


s, F = pd.read_csv(M.ROOT / "results/scores_clips.csv"), np.load(M.DATA / "fp/clips.npz")
for band in ("fourier_codec", "fourier_sonics_nomp3"):
    f = F[band]; get = lambda c: (f[(q := s[s.cond == c].sort_values("item")).index], q.item.values)
    for t in M.TONES: (a, i), (b, _) = get(f"nam_{t}"), get(f"conv_{t}"); test(f"NAM {t} vs amp, {'5-16' if band == 'fourier_codec' else '1-8'} kHz", a, b, i)
    (a, i), (b, _) = get("codec_encodec"), get("conv_crunch"); test(f"EnCodec vs amp, {'5-16' if band == 'fourier_codec' else '1-8'} kHz", a, b, i)
s, F = pd.read_csv(M.ROOT / "results/scores_demucs.csv"), np.load(M.DATA / "fp/demucs.npz")
for x, y in (("sep_vocals", "true_vocals"), ("sep_novocals", "true_novocals"), ("sep_resum", "true_mix")):
    p, q = (s[s.cond == c].reset_index().set_index("item")["index"] for c in (x, y)); it = p.index.intersection(q.index); f = F["fourier_codec"]; test(f"HTDemucs {x} vs {y}, 5-16 kHz", f[p[it]], f[q[it]], np.arange(len(it)))
pd.DataFrame(rows).to_csv(M.ROOT / "results/check_purpose_built.csv", index=False); print("purpose DONE")
