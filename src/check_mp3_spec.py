"""Do the published SONICS models react to the 16 kHz / ~35 kbps MP3 step? Same songs with and without it, 0.5 threshold."""
import numpy as np, pandas as pd
import material as M, analyse as A
d = pd.read_csv(M.ROOT / "results" / "scores_controls.csv"); rng = np.random.default_rng(M.SEED); rows = []
for det, raw in (("spec_a120", "spec_a120_nomp3"), ("spec_g120", "spec_g120_nomp3"), ("spec_a5_mean", "spec_a5_nomp3_mean"), ("spec_g5_mean", "spec_g5_nomp3_mean")):
    for g, q in d.groupby("set"):
        q = q.dropna(subset=[det, raw])
        rows.append(dict(detector=det, songs=g, flagged_original=(q[raw] > .5).mean(), flagged_after_mp3=(q[det] > .5).mean(), **{k: v for k, v in A.compare(q[det].values, q[raw].values, .5, rng).items() if k in ("n", "only_test", "only_ctrl", "diff", "lo", "hi", "p_mcnemar")}))
r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results" / "check_mp3_spec.csv", index=False); print(r.to_string(index=False, float_format="%.3f"))
