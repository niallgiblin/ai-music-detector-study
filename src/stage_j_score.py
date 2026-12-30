"""Score Stage J (STAGE_J_PROTOCOL.md) with the code of Stage D: nine detectors and WhyFlagged. The controls are scored again in the same run.

    python src/stage_j_score.py final               TONEX renders -> cabinet, 44.1 kHz, -14 LUFS, as for the other amps -> data/final/tonex_<tone>
    python src/stage_j_score.py cpu|spec|ast SET    SET: clips (240 x 6), mixes (135 x 6), tuned (134 x 3), ozone (135 x 4) or new (new songs x 2) -> results/stage_j/<set>_{cpu,spec,ast}.csv. spec and ast resume.
    python src/stage_j_score.py summary             results/stage_j_tonex.csv: counts, paired tests and verdicts, by the rules in the protocol
    python src/stage_j_score.py summary_tuned       results/stage_j_tuned.csv: the same for the tuned vocals
    python src/stage_j_score.py summary_ozone       results/stage_j_ozone.csv: the same for Ozone
    python src/stage_j_score.py summary_new         results/stage_j_autotune_new.csv: Auto-Tune on the new songs
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soundfile as sf
import material as M, stage_d_score as Q

OUT = Q.OUT = M.ROOT / "results/stage_j"; Q.CACHE = M.DATA / "stage_j/cache"; LIMIT = int(os.environ.get("LIMIT", 0))
CONDS = [f"{k}_{t}" for t in M.TONES for k in ("conv", "tonex")]; DECODERS = ("encodec_family", "upsampler_44k1", "upsampler_48k", "suno_family")
TUNED = ["untouched", "melodyne", "autotune"]; OZONE = ["untouched", "ozone_master", "ozone_stem_eq", "ozone_unlimiter"]
DET = ["spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics", "cepstral_codec", "lofcz", "ast60"]


def jobs(which):
    """The clips, and the main study's mixes: each song with the same medley, guitar as loud as the rest."""
    if which == "tuned": J = [(dict(cond=c, item=r.song), ("tuned", c, r.part, r.start_s, r.song, r.song_at_s - 20)) for r in pd.read_csv(M.DATA / "meta/stage_j_vocals.csv").itertuples() for c in TUNED]
    elif which == "new": J = [(dict(cond=c, item=p.stem), ("new", c, p.stem)) for p in sorted((M.DATA / "stage_j/new/vocal").glob("*.flac")) for c in ("untouched", "autotune")]
    elif which == "ozone": J = [(dict(cond=c, item=g), ("ozone", c, g)) for g in M.songs("musdb") + M.songs("musdb_train") for c in OZONE]
    elif which == "clips": J = [(dict(cond=c, item=i), ("clip", c, i)) for i in range(1, 241) for c in CONDS]
    else: n = len(M.medley_plan()); J = [(dict(cond=c, item=g), ("mix", g, c, j % n, 0)) for j, g in [*enumerate(M.songs("musdb")), *enumerate(M.songs("musdb_train"), 50)] for c in CONDS]
    return J[: LIMIT or None]


old_build = Q.build
def tuned(cond, part, start, song, at):
    """One minute of song: its drums and bass with the vocal from the file Melodyne got (the control) or gave back, at the control's level."""
    import stage_b_material as B
    n, get = 60 * M.SR, lambda d: sf.read(M.DATA / "stage_j" / d / f"{part}.wav", start=start * M.SR, frames=60 * M.SR, dtype="float32")[0]
    v = get("to_render/vocals"); w = v if cond == "untouched" else B.rms_match(get(f"rendered/{cond}"), v); return M.normalise(w + B.stem(song, ("drums", "bass"))[at * M.SR: at * M.SR + n])


def build(j):
    if j[0] not in ("clip", "mix", "tuned", "ozone", "new"): return old_build(j)
    if j[0] == "new":
        import stage_b_material as B
        v, k, w = [sf.read(M.DATA / "stage_j/new" / d / f"{j[2]}.flac", dtype="float32")[0] for d in ("vocal", "backing", "vocal" if j[1] == "untouched" else j[1])]; x = M.normalise(k + (w if j[1] == "untouched" else B.rms_match(w, v))); return x, x[:, None], M.SR, len(x) / M.SR
    if j[0] == "ozone": x, sr = sf.read(M.DATA / "stage_j" / ("to_render/ozone" if j[1] == "untouched" else f"rendered/{j[1]}") / f"{j[2]}.flac", dtype="float32", always_2d=True); assert sr == M.SR; return M.normalise(x.mean(1)), x, sr, len(x) / sr
    if j[0] == "tuned": x = tuned(*j[1:]); return x, x[:, None], M.SR, len(x) / M.SR
    x = M.normalise(M.clip(*j[1:])) if j[0] == "clip" else M.mix(*j[1:]); return x, x[:, None], M.SR, len(x) / M.SR
Q.build, Q.jobs = build, jobs


def finish(a): c, i = a; x = M.finish(c, i); sf.write(M.DATA / "final" / c / f"{i}.wav", x, M.SR, subtype=sf.info(M.DATA / "final/conv_clean/1.wav").subtype); return float(np.abs(x).max())


def final():
    J = [(f"tonex_{t}", i) for t in M.TONES for i in range(1, 241)]; [(M.DATA / "final" / c).mkdir(exist_ok=True) for c, _ in J[::240]]
    with ProcessPoolExecutor(Q.WORKERS) as ex: p = list(ex.map(finish, J, chunksize=8))
    print(f"final DONE {len(p)} clips, highest peak {max(p):.3f}", flush=True)


def gpu(kind, which):
    import detectors as D, stage_b_score as SBS
    f = OUT / f"{which}_{kind}.csv"; rows = pd.read_csv(f).to_dict("records") if f.exists() else []; done = {(r["cond"], str(r["item"])) for r in rows}; J = jobs(which); t = time.time(); new = 0
    for info, _ in J:
        if (info["cond"], str(info["item"])) in done: continue
        z = np.load(Q.key(which, info))
        if kind == "ast": r = dict(ast60=SBS.ast60(z["x60"].astype(np.float32) / 16384))
        else: m = z["m16"].astype(np.float32) / 16384; r = {n + "_mean": float(D.spec_scores(n, Q.loop(m, 80000), "mps").mean()) for n in ("spec_a5", "spec_g5")} | {n: float(D.spec_scores(n, Q.loop(m, 1920000), "mps")[0]) for n in ("spec_a120", "spec_g120")}
        rows.append(info | r); new += 1
        if new % 60 == 0: pd.DataFrame(rows).to_csv(f, index=False); print(f"{which} {kind} {len(rows)}/{len(J)} {time.time() - t:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f, index=False); print(f"{which} {kind} DONE {len(rows)}/{len(J)} {time.time() - t:.0f}s", flush=True)


def summary():
    import analyse as A; from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(M.SEED); rows = []
    for which in ("clips", "mixes"):
        d = pd.read_csv(OUT / f"{which}_cpu.csv")
        for k in ("spec", "ast"): d = d.merge(pd.read_csv(OUT / f"{which}_{k}.csv"), on=["cond", "item"], validate="1:1")
        d["wf_decoder"] = d.comb.isin(DECODERS).astype(float); assert len(d) == len(jobs(which)) and d[DET].notna().all().all()
        for n in (*DET, "wf_decoder"):
            w = d.pivot(index="item", columns="cond", values=n); q = [dict(set=which, detector=n, tone=t, tonex=int((w[f"tonex_{t}"] > .5).sum()), emissary=int((w[f"conv_{t}"] > .5).sum()), **A.compare(w[f"tonex_{t}"].values, w[f"conv_{t}"].values, .5, rng, 3)) for t in M.TONES]
            for r, p in zip(q, multipletests([r["p_mcnemar"] for r in q], method="holm")[1]): r["p_holm"] = p; r["verdict"] = "raises flags" if p < .05 and r["only_test"] > r["only_ctrl"] else "safe" if r["hi"] < .05 else "not settled"
            rows += q
    r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results/stage_j_tonex.csv", index=False)
    for which, g in r.groupby("set", sort=False): print(f"\n{which}, n = {g.n.iloc[0]}\n" + g[["detector", "tone", "tonex", "emissary", "only_test", "only_ctrl", "diff", "lo", "hi", "hi_adj", "p_holm", "logit_shift", "verdict"]].round(3).to_string(index=False))


def summary_tuned():
    """ast60 is the main test. Holm runs over the two tuning tools; with one tool scored, its p is doubled, which is the most Holm can do."""
    import analyse as A; from statsmodels.stats.multitest import multipletests
    d = pd.read_csv(OUT / "tuned_cpu.csv"); rng = np.random.default_rng(M.SEED); rows = []; tools = [c for c in TUNED if c != "untouched"]
    for k in ("spec", "ast"): d = d.merge(pd.read_csv(OUT / f"tuned_{k}.csv"), on=["cond", "item"], validate="1:1")
    d["wf_decoder"] = d.comb.isin(DECODERS).astype(float); assert len(d) == len(jobs("tuned")) and d[DET].notna().all().all()
    for n in ("ast60", *[x for x in DET if x != "ast60"], "wf_decoder"):
        w = d.pivot(index="item", columns="cond", values=n); q = [dict(detector=n, role="main" if n == "ast60" else "secondary", tool=t, tuned=int((w[t] > .5).sum()), untouched=int((w.untouched > .5).sum()), **A.compare(w[t].values, w.untouched.values, .5, rng, 2)) for t in tools]
        for r, p in zip(q, multipletests([r["p_mcnemar"] for r in q], method="holm")[1] if len(tools) > 1 else [min(1.0, 2 * q[0]["p_mcnemar"])]): r["p_holm"] = p; r["verdict"] = "raises flags" if p < .05 and r["only_test"] > r["only_ctrl"] else "safe" if r["hi"] < .05 else "not settled"
        rows += q
    r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results/stage_j_tuned.csv", index=False); print(f"tuned vocals in full mixes, n = {r.n.iloc[0]}\n" + r[["detector", "role", "tool", "tuned", "untouched", "only_test", "only_ctrl", "diff", "lo", "hi", "hi_adj", "p_holm", "logit_shift", "verdict"]].round(3).to_string(index=False))


def summary_ozone():
    import analyse as A; from statsmodels.stats.multitest import multipletests
    d = pd.read_csv(OUT / "ozone_cpu.csv"); rng = np.random.default_rng(M.SEED); rows = []
    for k in ("spec", "ast"): d = d.merge(pd.read_csv(OUT / f"ozone_{k}.csv"), on=["cond", "item"], validate="1:1")
    d["wf_decoder"] = d.comb.isin(DECODERS).astype(float); assert len(d) == len(jobs("ozone")) and d[DET].notna().all().all()
    for n in (*DET, "wf_decoder"):
        w = d.pivot(index="item", columns="cond", values=n); q = [dict(detector=n, cond=c, after=int((w[c] > .5).sum()), untouched=int((w.untouched > .5).sum()), **A.compare(w[c].values, w.untouched.values, .5, rng, 3)) for c in OZONE[1:]]
        for r, p in zip(q, multipletests([r["p_mcnemar"] for r in q], method="holm")[1]): r["p_holm"] = p; r["verdict"] = "raises flags" if p < .05 and r["only_test"] > r["only_ctrl"] else "safe" if r["hi"] < .05 else "not settled"
        rows += q
    r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results/stage_j_ozone.csv", index=False); print(f"Ozone, full mixes, n = {r.n.iloc[0]}\n" + r[["detector", "cond", "after", "untouched", "only_test", "only_ctrl", "diff", "lo", "hi", "hi_adj", "p_holm", "logit_shift", "verdict"]].round(3).to_string(index=False))


def summary_new():
    """One main test, ast60, uncorrected. The other eight and "names a decoder": Holm over the nine."""
    import analyse as A; from statsmodels.stats.multitest import multipletests
    d = pd.read_csv(OUT / "new_cpu.csv"); rng = np.random.default_rng(M.SEED); rows = []
    for k in ("spec", "ast"): d = d.merge(pd.read_csv(OUT / f"new_{k}.csv"), on=["cond", "item"], validate="1:1")
    d["wf_decoder"] = d.comb.isin(DECODERS).astype(float); assert len(d) == len(jobs("new")) and d[DET].notna().all().all()
    for n in ("ast60", *[x for x in DET if x != "ast60"], "wf_decoder"): w = d.pivot(index="item", columns="cond", values=n); rows.append(dict(detector=n, role="main" if n == "ast60" else "secondary", tuned=int((w.autotune > .5).sum()), untouched=int((w.untouched > .5).sum()), **A.compare(w.autotune.values, w.untouched.values, .5, rng, 1)))
    for r, p in zip(rows, [rows[0]["p_mcnemar"], *multipletests([r["p_mcnemar"] for r in rows[1:]], method="holm")[1]]): r["p_corrected"] = p; r["verdict"] = "raises flags" if p < .05 and r["only_test"] > r["only_ctrl"] else "safe" if r["hi"] < .05 else "not settled"
    r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results/stage_j_autotune_new.csv", index=False); print(f"hard Auto-Tune, new songs, n = {r.n.iloc[0]}\n" + r[["detector", "role", "tuned", "untouched", "only_test", "only_ctrl", "diff", "lo", "hi", "p_mcnemar", "p_corrected", "logit_shift", "shift_lo", "shift_hi", "verdict"]].round(3).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); a = sys.argv[1:]
    dict(final=final, summary=summary, summary_tuned=summary_tuned, summary_ozone=summary_ozone, summary_new=summary_new)[a[0]]() if a[0] in ("final", "summary", "summary_tuned", "summary_ozone", "summary_new") else Q.run_cpu(a[1]) if a[0] == "cpu" else gpu(*a[:2])
