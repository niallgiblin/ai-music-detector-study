"""Score the TONEX set of Stage J (STAGE_J_PROTOCOL.md) with the code of Stage D: nine detectors and WhyFlagged. Emissary is scored again in the same run.

    python src/stage_j_score.py final               TONEX renders -> cabinet, 44.1 kHz, -14 LUFS, as for the other amps -> data/final/tonex_<tone>
    python src/stage_j_score.py cpu|spec|ast SET    SET: clips (240 x 6) or mixes (135 x 6) -> results/stage_j/<set>_{cpu,spec,ast}.csv. spec and ast resume.
    python src/stage_j_score.py summary             results/stage_j_tonex.csv: counts, paired tests and verdicts, by the rules in the protocol
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soundfile as sf
import material as M, stage_d_score as Q

OUT = Q.OUT = M.ROOT / "results/stage_j"; Q.CACHE = M.DATA / "stage_j/cache"; LIMIT = int(os.environ.get("LIMIT", 0))
CONDS = [f"{k}_{t}" for t in M.TONES for k in ("conv", "tonex")]; DECODERS = ("encodec_family", "upsampler_44k1", "upsampler_48k", "suno_family")
DET = ["spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics", "cepstral_codec", "lofcz", "ast60"]


def jobs(which):
    """The clips, and the main study's mixes: each song with the same medley, guitar as loud as the rest."""
    if which == "clips": J = [(dict(cond=c, item=i), ("clip", c, i)) for i in range(1, 241) for c in CONDS]
    else: n = len(M.medley_plan()); J = [(dict(cond=c, item=g), ("mix", g, c, j % n, 0)) for j, g in [*enumerate(M.songs("musdb")), *enumerate(M.songs("musdb_train"), 50)] for c in CONDS]
    return J[: LIMIT or None]


old_build = Q.build
def build(j):
    if j[0] not in ("clip", "mix"): return old_build(j)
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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); a = sys.argv[1:]
    dict(final=final, summary=summary)[a[0]]() if a[0] in ("final", "summary") else Q.run_cpu(a[1]) if a[0] == "cpu" else gpu(*a[:2])
