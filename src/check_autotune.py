"""Follow-up to Stage D's `pitch` set, added 24 Dec 2026 after its result was seen: hard Auto-Tune in a full mix took `ast60` from 2 to 7 flags in 49 songs (raw p = 0.06). Is that real?

    new_songs   86 MUSDB *training* songs, otherwise Stage D's steps: the 30 s with most singing, looped to 60 s for ast60
    longer      all 135 songs, the 60 s with most singing, no loop

Decided before scoring. Primary, one per test: autotune_hard in the full mix on `ast60`; confirmed if McNemar p < .05 with more flags after tuning.
Secondary, Holm-corrected within each test: melodyne_natural in the mix on `ast60`; both tunings of the bare vocal on `spec_a5_mean` (new_songs only).

Added after `longer` was seen: `resynth`, the 60 s vocals through the same Praat resynthesis with their pitch unchanged. Is it the tuning, or the tool? Compared with the untouched mix and with both tunings; descriptive.

    .venv/bin/python src/check_autotune.py render|score new_songs|longer        writes results/stage_d/check_autotune_<test>.csv
    .venv/bin/python src/check_autotune.py resynth                              adds a column to the longer test
    .venv/bin/python src/check_autotune.py summary                              writes results/stage_d_check_autotune.csv
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time
import numpy as np, pandas as pd, soxr
from multiprocessing import Pool
from statsmodels.stats.multitest import multipletests
import material as M, detectors as D, analyse as A, stage_b_material as B, stage_b_score as SB, stage_d_material as SD

C, SECONDS, CACHE = ("true", "melodyne_natural", "autotune_hard"), dict(new_songs=30, longer=60), SD.D_DIR / "cache" / "check_autotune"
songs = lambda test: M.songs("musdb_train") if test == "new_songs" else M.songs("musdb") + M.songs("musdb_train")


def render(job):
    test, g = job; out = CACHE / test / f"{g}.npz"
    if out.exists(): return
    n = SECONDS[test]; v, r = B.stem(g, ("vocals",)), B.stem(g, ("drums", "bass")); i = int(np.convolve((v.reshape(-1, M.SR) ** 2).mean(1), np.ones(n), "valid").argmax()) * M.SR; v, r, z = v[i: i + n * M.SR], r[i: i + n * M.SR], {}
    for c in C:
        w = v if c == "true" else B.rms_match(SD.tune_psola(v, M.SR, c), v)
        z[f"{c}_mix"] = SB.loop(soxr.resample(M.normalise(w + r), M.SR, 16000, quality="VHQ"), 960000).astype(np.float32)
        if test == "new_songs": z[f"{c}_vocal"] = D.to_sonics_format(M.normalise(w))[0].astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True); np.savez(out, **z)


def score(test):
    rows = []
    for g in songs(test):
        z = np.load(CACHE / test / f"{g}.npz"); r = dict(song=g, home="test" if g in set(M.songs("musdb")) else "train", **{f"ast60_{c}_mix": SB.ast60(z[f"{c}_mix"]) for c in C})
        if test == "new_songs": r.update({f"spec_a5_mean_{c}_vocal": float(D.spec_scores("spec_a5", SB.loop(z[f"{c}_vocal"], 80000), "mps").mean()) for c in C})
        rows.append(r)
    pd.DataFrame(rows).to_csv(M.ROOT / f"results/stage_d/check_autotune_{test}.csv", index=False)


def render_same_pitch(g):
    import parselmouth; from parselmouth.praat import call
    out = CACHE / "resynth" / f"{g}.npy"
    if out.exists(): return
    v, r = B.stem(g, ("vocals",)), B.stem(g, ("drums", "bass")); i = int(np.convolve((v.reshape(-1, M.SR) ** 2).mean(1), np.ones(60), "valid").argmax()) * M.SR; v, r = v[i: i + 60 * M.SR], r[i: i + 60 * M.SR]
    m = call(parselmouth.Sound(v.astype(np.float64), sampling_frequency=float(M.SR)), "To Manipulation", 0.01, 75.0, 600.0); y = call(m, "Get resynthesis (overlap-add)").values[0].astype(np.float32); y = np.pad(y, (0, max(0, len(v) - len(y))))[: len(v)]
    out.parent.mkdir(parents=True, exist_ok=True); np.save(out, soxr.resample(M.normalise(B.rms_match(y, v) + r), M.SR, 16000, quality="VHQ").astype(np.float32))


def resynth():
    with Pool(int(os.environ.get("WORKERS", 4))) as p: p.map(render_same_pitch, songs("longer"), 1)
    f = M.ROOT / "results/stage_d/check_autotune_longer.csv"; d = pd.read_csv(f); d["ast60_resynth_only_mix"] = [SB.ast60(np.load(CACHE / "resynth" / f"{g}.npy")) for g in d.song]; d.to_csv(f, index=False)


def summary():
    out = []
    for test in SECONDS:
        d = pd.read_csv(M.ROOT / f"results/stage_d/check_autotune_{test}.csv"); q = []
        for role, c, det, where in (("primary", "autotune_hard", "ast60", "mix"), ("secondary", "melodyne_natural", "ast60", "mix"), ("secondary", "autotune_hard", "spec_a5_mean", "vocal"), ("secondary", "melodyne_natural", "spec_a5_mean", "vocal")):
            if f"{det}_{c}_{where}" in d:
                a = A.compare(d[f"{det}_{c}_{where}"].values, d[f"{det}_true_{where}"].values, .5, np.random.default_rng(M.SEED), 1)
                q.append(dict(test=test, role=role, tuning=c, heard_in=where, detector=det, **{k: a[k] for k in ("n", "ctrl_rate", "test_rate", "only_test", "only_ctrl", "diff", "lo", "hi", "p_mcnemar")}))
        if "ast60_resynth_only_mix" in d:
            for a_, b_ in (("resynth_only", "true"), ("autotune_hard", "resynth_only"), ("melodyne_natural", "resynth_only")):
                a = A.compare(d[f"ast60_{a_}_mix"].values, d[f"ast60_{b_}_mix"].values, .5, np.random.default_rng(M.SEED), 1); q.append(dict(test=test, role="control", tuning=f"{a_} against {b_}", heard_in="mix", detector="ast60", **{k: a[k] for k in ("n", "ctrl_rate", "test_rate", "only_test", "only_ctrl", "diff", "lo", "hi", "p_mcnemar")}, logit_shift=a.get("logit_shift"), p_wilcoxon=a.get("p_wilcoxon")))
        q = pd.DataFrame(q); s = q.role == "secondary"; q.loc[s, "p_holm"] = multipletests(q.p_mcnemar[s], method="holm")[1]; out.append(q)
    out = pd.concat(out); out.to_csv(M.ROOT / "results/stage_d_check_autotune.csv", index=False); print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    t, what = time.time(), sys.argv[1]
    if what in ("summary", "resynth"): globals()[what]()
    elif what == "score": score(sys.argv[2])
    else:
        with Pool(int(os.environ.get("WORKERS", 4))) as p: p.map(render, [(sys.argv[2], g) for g in songs(sys.argv[2])], 1)
    print(what, *sys.argv[2:], f"{time.time() - t:.0f}s")
