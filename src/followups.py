"""Paired analysis of follow-ups A (stem separation) and C (MusicGen). Exploratory. Items missing on either side are dropped from that pair."""
import numpy as np, pandas as pd
import material as M, analyse as A
R = M.ROOT / "results"; rng = np.random.default_rng(M.SEED); rows = []
SETS = {"demucs": [("sep_vocals", "true_vocals"), ("sep_novocals", "true_novocals"), ("sep_resum", "true_mix")], "gen": [("codec32", "human"), ("generated", "human"), ("generated", "codec32")]}
DET = {"demucs": ["spec_a120", "spec_a120_nomp3", "spec_g120", "spec_g120_nomp3", "spec_a5_mean", "spec_a5_nomp3_mean", "spec_g5_mean", "spec_g5_nomp3_mean", "fourier_codec", "fourier_sonics"],
       "gen": ["spec_a5_mean", "spec_a5_nomp3_mean", "spec_g5_mean", "spec_g5_nomp3_mean", "fourier_codec", "fourier_sonics"]}
for w, pairs in SETS.items():
    d = A.load(w)
    for a, b in pairs:
        for det in DET[w]:
            p = d.pivot(index="item", columns="cond", values=det)[[a, b]].dropna(); rows.append(dict(set=w, test=a, control=b, detector=det, **A.compare(p[a].values, p[b].values, .5, rng)))
T = pd.DataFrame(rows); T.to_csv(R / "followups.csv", index=False)
print(T[["set", "test", "control", "detector", "n", "ctrl_rate", "test_rate", "only_test", "only_ctrl", "diff", "lo", "hi", "p_mcnemar", "logit_shift"]].to_string(index=False, float_format="%.3f")); print("followups DONE")
