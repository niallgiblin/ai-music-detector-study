"""May `lofcz` go into `whyflagged explain`? The four checks at the end of STAGE_E_PROTOCOL.md. No GPU, about 2 minutes.

    python src/check_lofcz.py            -> results/stage_e/lofcz_{same,hybrids}.csv (failed checks 1 and 3)
    python src/check_lofcz.py again      the second version, on new songs -> results/stage_e/lofcz_again_{same,hybrids}.csv
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soxr
from scipy import signal
from scipy.stats import wilcoxon
import material as M, check_explain as C
from whyflagged import explain as X

PLACE = dict(fresh="stage_d/suno_check/fresh", other="stage_h/other"); SUNO = ("suno_v4_5", "suno_v5", "suno_v5_5"); WORKERS = int(os.environ.get("WORKERS", 3))


def heard(cond, item, tool=True):
    """120 s at 16 kHz, resampled as in the command, or as in the study."""
    import score as S, stage_d_score as Q
    x = M.backing(item) if cond == "musdb" else S.load_song(M.DATA / "fma/test" / f"{item}.mp3")[0] if cond == "human_fma" else Q.build(("file", str(M.DATA / PLACE.get(cond, f"stage_d/modern_gen/{cond}") / f"{item}.mp3"), 120))[0]
    return signal.resample_poly(x, 160, 441).astype(np.float32) if tool else soxr.resample(x, M.SR, 16000, quality="VHQ")


def same(a):
    import stage_b_score as B
    return dict(cond=a[0], item=a[1], command=X.Lofcz().score(heard(*a)), study=B.lofcz(heard(*a, tool=False)))


def hybrid(a):
    j, human, ai = a; f = X.Lofcz(); score = f.score; g = C.seed("lofcz", j); x, y = X.even(heard(*human)), heard(*ai); y = X.even(X.fit(y, len(x))); parts = X.Bands(x); i = 3 + int(g.integers(2)); on = np.zeros(parts.n, bool); on[i: i + 3] = True; z = X.even(parts.swap(~on, y).astype(np.float32))
    swap, check = X.music(); swap, check = ([X.fit(d, max(len(d), len(z))) for d in q] for q in (swap, check)); q = X.ask(score, X.Bands(z), 2, 10, swap, check); e = np.array([p["effect"] for p in q["parts"]])
    return dict(human=human[1], ai=ai[1], ai_parts=" ".join(map(str, np.flatnonzero(on))), p_human=score(x), p_ai=score(y), p_hybrid=score(z), auc=C.auc(e, on), deaf=float(np.abs(e[:3]).max()), top=" + ".join(q["top"]), drop=q["check"]["drop"], others=q["check"]["others_drop"], **{f"e{k}": v for k, v in enumerate(e)})


if __name__ == "__main__":
    again = sys.argv[1:] == ["again"]; c = C.cast(); h = C.table(); h = h[h.cond != "ai_sonics"]; name = "lofcz_again" if again else "lofcz"
    if again:
        spent = set(c["A"] + c["B"] + c["base"]); free = h[(h[C.DET] <= .5).all(axis=1) & np.array([k not in spent for k in zip(h.cond, h["item"])])]; base = [k for s in ("human_fma", "musdb") for k in free[free.cond == s].sample(6, random_state=29)[["cond", "item"]].itertuples(index=False, name=None)]
        J = [(k, p.stem) for k in ("fresh", "other") for p in sorted((M.DATA / PLACE[k]).glob("*.mp3"))]; pool = [i for k, i in J if k == "fresh"]; ai = [("fresh", i) for v in ("v4.5", "v5__", "v5.5") for i in pd.Series([i for i in pool if i.startswith(v)]).sample(4, random_state=29)]
    else:
        s = pd.read_csv(M.ROOT / "results/stage_d/modern_gen_cpu.csv", dtype={"item": str}); s = s[s.cond.isin(SUNO)]; base = c["base"]; J = [*zip(h.cond, h["item"]), *zip(s.cond, s["item"])]
        ai = [t for v in SUNO for t in s[(s.cond == v) & (s.lofcz > .5)][["cond", "item"]].sample(4, random_state=28).itertuples(index=False, name=None)]
    with ProcessPoolExecutor(WORKERS) as ex: H = ex.map(hybrid, [(j, b, a) for j, (b, a) in enumerate(zip(base, ai))]); S = pd.DataFrame(ex.map(same, J, chunksize=8)); H = pd.DataFrame(H)
    H["deaf"] = H[["e0", "e1"] if again else ["e0", "e1", "e2"]].abs().max(axis=1); S.to_csv(C.OUT / f"{name}_same.csv", index=False); H.to_csv(C.OUT / f"{name}_hybrids.csv", index=False); d = (S.command - S.study).abs(); f = H[H.p_hybrid > .5]; print(H.round(3).to_string(index=False))
    print(f"\n1. {len(S)} songs, other verdict: {int(((S.command > .5) != (S.study > .5)).sum())}, largest difference {d.max():.4f}, over 0.05: {int((d > .05).sum())}, flagged: {S.groupby('cond').command.agg(lambda v: int((v > .5).sum())).to_dict()}")
    print(f"2. {len(f)} of {len(H)} hybrids flagged, mean AUC {f.auc.mean():.3f}, worst {f.auc.min():.2f}\n3. largest effect of a band it cannot hear {H.deaf.max():.4f}\n4. drop {f['drop'].mean():.2f} against {f.others.mean():.2f}, better in {int((f['drop'] > f.others).sum())}, p = {wilcoxon(f['drop'], f.others, alternative='greater').pvalue:.5f}")
