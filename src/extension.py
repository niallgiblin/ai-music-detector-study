"""Question 3 with all full-length (>=140 s) MUSDB songs: original test split, train extension and pooled, plus a medley cluster bootstrap."""
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
import material as M, analyse as A

R = M.ROOT / "results"; rng = np.random.default_rng(M.SEED)
old, new = A.load("mixes").assign(part="original"), A.load("mixes_ext").assign(part="extension")
d = pd.concat([old, new], ignore_index=True); t95 = pd.read_csv(R / "summary_gate.csv").query("level == 'mixes'").set_index("detector").t95
rows, rates = [], []
for det in ("spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics"):
    for lv in (0, -6):
        for part in ("original", "extension", "pooled"):
            q = d[(d.level == lv) & ((d.part == part) | (part == "pooled"))]; w = q.pivot(index="item", columns="cond", values=det).dropna(); med = q.drop_duplicates("item").set_index("item").medley[w.index].values
            for tname, thr in (("0.5", .5), ("95% recall", t95[det])):
                for c in w: rates.append(dict(detector=det, gain=lv, part=part, threshold=tname, cond=c, n=len(w), rate=(w[c] > thr).mean()))
                for fam, pairs in (("primary", [(f"nam_{x}", f"conv_{x}") for x in M.TONES]), ("secondary", [(f"rig_{x}", f"conv_{x}") for x in M.TONES]), ("sensitivity", [("codec_encodec", "conv_crunch")])):
                    nfam = len(pairs)
                    for a, b in pairs:
                        r = A.compare(w[a].values, w[b].values, thr, rng, n_family=nfam); diff = (w[a].values > thr).astype(float) - (w[b].values > thr)
                        g = pd.DataFrame(dict(m=med, x=diff)).groupby("m").x.agg(["sum", "size"]).values; i = rng.integers(0, len(g), (4000, len(g))); s = g[i].sum(1); bs = s[:, 0] / s[:, 1]
                        rows.append(dict(detector=det, gain=lv, part=part, threshold=tname, family=fam, test=a, control=b, **r, cluster_lo=np.percentile(bs, 2.5), cluster_hi=np.percentile(bs, 97.5)))
T = pd.DataFrame(rows); T["p_mcnemar_holm"] = T.groupby(["detector", "gain", "part", "threshold", "family"]).p_mcnemar.transform(lambda p: multipletests(p, method="holm")[1])
T.to_csv(R / "extension_tests.csv", index=False); pd.DataFrame(rates).to_csv(R / "extension_rates.csv", index=False)
print(T[(T.threshold == "0.5") & (T.part == "pooled") & (T.family != "secondary")][["detector", "gain", "test", "n", "ctrl_rate", "test_rate", "only_test", "only_ctrl", "diff", "lo", "hi", "hi_adj", "cluster_lo", "cluster_hi", "p_mcnemar_holm"]].to_string(index=False, float_format="%.3f"))
print("extension DONE")
