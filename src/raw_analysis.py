"""Same tests as analyse.py, but on 16 kHz audio WITHOUT the MP3 step: closer to a full-quality upload. SpecTTTra only (the codec-fitted Fourier detector never used MP3)."""
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
import material as M, analyse as A
R = M.ROOT / "results"; rng = np.random.default_rng(M.SEED); rd = lambda n: pd.read_csv(R / f"scores_{n}.csv"); gate, tests, rates = [], [], []
S5 = ["spec_a5_nomp3_mean", "spec_a5_nomp3_max", "spec_g5_nomp3_mean", "spec_g5_nomp3_max"]; L = ["spec_a120_nomp3", "spec_g120_nomp3"]; LM = L + ["spec_a5_nomp3_mean", "spec_g5_nomp3_mean"]
mix = pd.concat([rd("mixes_raw"), rd("mixes_ext")], ignore_index=True)
for level, d, ctl, dets in (("clips", rd("clips_raw"), rd("controls30_raw"), S5), ("medleys", rd("medleys"), rd("controls"), LM), ("mixes 0 LU", mix[mix.level == 0], rd("controls"), LM), ("mixes -6 LU", mix[mix.level == -6], rd("controls"), LM)):
    ai = ctl.set.eq("ai_sonics")
    for det in dets:
        t95 = ctl[ai][det].quantile(.05); gate.append(dict(level=level, detector=det, ai=(ctl[ai][det] > .5).mean(), **{k: (v[det] > .5).mean() for k, v in ctl[~ai].groupby("set")}, human=(ctl[~ai][det] > .5).mean(), t95=t95))
        w = d.pivot(index="item", columns="cond", values=det).dropna(); ok = gate[-1]["ai"] >= .8 and gate[-1]["human"] <= .1; gate[-1]["passed"] = ok
        for name, thr in (("0.5", .5), ("95% recall", t95)):
            rates += [dict(level=level, detector=det, threshold=name, cond=c, n=len(w), rate=(w[c] > thr).mean()) for c in w]
            for fam, ps in (("primary", [(f"nam_{x}", f"conv_{x}") for x in M.TONES]), ("secondary", [(f"rig_{x}", f"conv_{x}") for x in M.TONES]), ("sensitivity", [("codec_encodec", "conv_crunch")])):
                tests += [dict(level=level, detector=det, passed=ok, threshold=name, family=fam, test=a, **A.compare(w[a].values, w[b].values, thr, rng, n_family=len(ps))) for a, b in ps]
G, T, Q = map(pd.DataFrame, (gate, tests, rates)); T["p_holm"] = T.groupby(["level", "detector", "threshold", "family"]).p_mcnemar.transform(lambda p: multipletests(p, method="holm")[1])
G.to_csv(R / "raw_gate.csv", index=False); T.to_csv(R / "raw_tests.csv", index=False); Q.to_csv(R / "raw_rates.csv", index=False)
print(G.to_string(index=False, float_format="%.3f")); print((100 * Q[Q.threshold == "0.5"].pivot_table(index=["level", "detector"], columns="cond", values="rate")).round(0).to_string())
p = T[T.family == "primary"].sort_values("hi", ascending=False); print(p[["level", "detector", "passed", "threshold", "test", "n", "ctrl_rate", "test_rate", "diff", "lo", "hi", "p_holm"]].head(14).to_string(index=False, float_format="%.3f")); print("raw DONE")
