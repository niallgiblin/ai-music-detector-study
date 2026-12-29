"""Stage F (STAGE_F_PROTOCOL.md): how often does a change nobody can hear flip a detector's verdict on a human song?

    python src/check_fragility.py fast [n]     eight detectors, all changes -> results/stage_f/fast.csv
    python src/check_fragility.py ast [n]      the 60 s transformer, on the GPU -> results/stage_f/ast.csv
    python src/check_fragility.py summary      results/stage_f_{changes,detectors,scores}.csv
    python src/check_fragility.py mp3          added after the results: fourier_sonics without its MP3 step -> results/stage_f/mp3_step.csv
Both runs continue where they stopped. `n` takes only the first n songs, for a trial.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys, time, zlib
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soxr
from scipy import signal
import material as M, detectors as D, check_explain as C

OUT = M.ROOT / "results/stage_f"; WORKERS = int(os.environ.get("WORKERS", 4)); SPEC = ("spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean")
FILE = ("round16", "dither16", "gain", "trip48"); CHANGES = ("full", *FILE, "poly", "store15", "dither16b", "repeat"); REPEATS = 20
ONLY = {"poly": lambda d: d not in ("fourier_codec", "cepstral_codec"), "store15": lambda d: d.startswith("spec_") or d == "ast60"}      # which detectors a change can reach
store = lambda y: (np.clip(np.round(y * 16384), -32768, 32767) / 16384).astype(np.float32)


def songs():
    h = C.table(); return h[h.cond != "ai_sonics"].reset_index(drop=True)


def changed(x, how, item):
    """The finished 44.1 kHz audio after a change to the file."""
    if how == "round16": return (np.clip(np.round(x * 32768.0), -32768, 32767) / 32768).astype(np.float32)
    if how.startswith("dither16"): g = np.random.default_rng(zlib.crc32(f"{how}|{item}".encode())); return (np.clip(np.round(x * 32768.0 + g.random(len(x)) - g.random(len(x))), -32768, 32767) / 32768).astype(np.float32)
    if how == "gain": return (x * 10 ** (-.1 / 20)).astype(np.float32)
    if how == "trip48": y = soxr.resample(soxr.resample(x, M.SR, 48000, quality="VHQ"), 48000, M.SR, quality="VHQ")[: len(x)]; return np.pad(y, (0, len(x) - len(y)))
    return x


def song(a):
    """Every version of one song, as the detectors hear it, with the scores that need no GPU."""
    import score as S, cepstral as K, stage_b_score as B
    k, cond, item, ast = a; x = M.backing(item) if cond == "musdb" else S.load_song(M.DATA / "fma/test" / f"{item}.mp3")[0]; out = []
    for how in CHANGES:
        if how == "repeat" and k >= REPEATS: continue
        y = changed(x, how, item); y16 = signal.resample_poly(y, 160, 441).astype(np.float32) if how == "poly" else soxr.resample(y, M.SR, 16000, quality="VHQ"); r = dict(cond=cond, item=item, change=how)
        if ast: n = 960000; z = C.E.fit(y16, max(n, len(y16))); i = max(0, (len(y16) - n) // 2); z = z[i: i + n].astype(np.float32); out.append((r, store(z) if how == "store15" else z)); continue
        m = D.to_sonics_format(y16, 16000)[0].astype(np.float32)
        if how not in ("poly", "store15"): f = D.fingerprint(y, *D.BANDS["fourier_codec"])[0]; r |= dict(fourier_codec=D.fourier_score("fourier_codec", f), cepstral_codec=float(K.cepstral_score_fp("cepstral_codec", f)[0]))
        if how != "store15": r |= dict(fourier_sonics=D.fourier_score("fourier_sonics", D.fingerprint(m, *D.BANDS["fourier_sonics"])[0]), lofcz=B.lofcz(y16))
        out.append((r, store(m) if how == "store15" else m))
    return out


def run(which, n=None):
    ast = which == "ast"; f = OUT / f"{which}{'_trial' if n else ''}.csv"; OUT.mkdir(parents=True, exist_ok=True); t = time.time(); h = songs(); done = set() if n or not f.exists() else set(pd.read_csv(f, dtype={"item": str})["item"])
    J = [(k, c, i, ast) for k, (c, i) in enumerate(zip(h.cond, h["item"])) if i not in done][:n]; score = {d: C.scorer(d) for d in (("ast60",) if ast else SPEC)}; rows = []
    if ast: import stage_b_score as B; score = {"ast60": B.ast60}                                      # not C.scorer: it stores 15-bit steps, which is what store15 tests
    if n: f.unlink(missing_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        it, q = iter(J), deque(); [q.append(ex.submit(song, j)) for _, j in zip(range(WORKERS + 1), it)]; k = 0
        while q:
            got = q.popleft().result(); [q.append(ex.submit(song, j)) for _, j in zip(range(1), it)]
            rows = [r | {d: s(y) for d, s in score.items()} for r, y in got]; pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False); k += 1
            if k % 20 == 0 or k == len(J): print(which, f"{k}/{len(J)}", f"{time.time() - t:.0f}s", flush=True)
    print(which, "DONE", f"{time.time() - t:.0f}s", flush=True)


def bare(a):
    """fourier_sonics without the MP3 step: with its own weights, and with weights fitted without the step."""
    import score as S
    cond, item = a; x = M.backing(item) if cond == "musdb" else S.load_song(M.DATA / "fma/test" / f"{item}.mp3")[0]; r = dict(item=item)
    for how in ("full", "round16", "gain"):
        f = D.fingerprint(soxr.resample(changed(x, how, item), M.SR, 16000, quality="VHQ"), *D.BANDS["fourier_sonics"])[0]; r |= {f"no_mp3_{how}": D.fourier_score("fourier_sonics", f), f"own_no_mp3_{how}": D.fourier_score("fourier_sonics_nomp3", f)}
    return r


def mp3():
    h = songs(); f = OUT / "mp3_step.csv"
    with ProcessPoolExecutor(WORKERS) as ex: t = pd.DataFrame(ex.map(bare, zip(h.cond, h["item"]), chunksize=8))
    t.to_csv(f, index=False)
    for k in ("no_mp3", "own_no_mp3"): b = t[f"{k}_full"] > .5; print(k, "flagged", int(b.sum()), "flips", {c: int(((t[f"{k}_{c}"] > .5) != b).sum()) for c in ("round16", "gain")})


def summary(trial=False):
    from scipy.stats import binomtest; from statsmodels.stats.multitest import multipletests; from statsmodels.stats.proportion import proportion_confint
    read = lambda w: pd.read_csv(OUT / f"{w}{'_trial' if trial else ''}.csv", dtype={"item": str}); t = read("fast").merge(read("ast"), on=["cond", "item", "change"], how="outer"); W = {d: t.pivot(index="item", columns="change", values=d) for d in C.DET}; old = songs().set_index("item"); rows, per = [], []
    for d, w in W.items():
        full = w.full; p = []
        for c in CHANGES[1:]:
            if c in ONLY and not ONLY[c](d): continue
            g = w[[c, "full"]].dropna(); a, b = g[c] > .5, g.full > .5; up, down = int((a & ~b).sum()), int((b & ~a).sum()); e = (g[c] - g.full); rows.append(dict(detector=d, change=c, n=len(g), gained=up, lost=down, raised=int((e > 0).sum()), lowered=int((e < 0).sum()), diff_median=e.abs().median(), diff_p95=e.abs().quantile(.95), diff_max=e.abs().max(), p=binomtest(up, up + down).pvalue if up + down else 1.0))
        q = [r for r in rows if r["detector"] == d and r["change"] in FILE]
        for r, v in zip(q, multipletests([r["p"] for r in q], method="holm")[1]): r["p_holm"] = v
        v = w[list(FILE)].gt(.5); flip = v.ne(full > .5, axis=0).any(axis=1); k, n = int(flip.sum()), len(w); lo, hi = proportion_confint(k, n, method="wilson")
        per.append(dict(detector=d, n=n, flagged=int((full > .5).sum()), flip_any=k, rate=k / n, lo=lo, hi=hi, lost=int((flip & (full > .5)).sum()), gained=int((flip & (full <= .5)).sum()), unstable=k / n >= .02))
        if "repeat" in w: assert (e := (w["repeat"] - full).abs().max()) <= .001, f"{d} is not repeatable: {e}"
        if ONLY["store15"](d): e = (w.store15 - old[d].reindex(w.index)).abs(); print(f"{d}: store15 against the stored score, largest difference {e.max():.4f}, over 0.01: {e[e > .01].round(3).to_dict()}")
    R, P = pd.DataFrame(rows), pd.DataFrame(per); any_ = {c: pd.concat([w[c] > .5 for w in W.values()], axis=1).any(axis=1) for c in ("full", *FILE)}; moved = pd.concat([any_[c] != any_["full"] for c in FILE], axis=1).any(axis=1)
    print("\n", R.round(4).to_string(index=False)); print("\n", P.round(4).to_string(index=False)); print(f"\nFlagged by at least one of nine: {int(any_['full'].sum())} in full precision,", {c: int(any_[c].sum()) for c in FILE}, f"; status changes under some file change: {int(moved.sum())} of {len(moved)}")
    L = pd.concat([w.assign(detector=d) for d, w in W.items()]).reset_index(); L["flips"] = L[list(FILE)].gt(.5).ne(L.full > .5, axis=0).any(axis=1); L["bin"] = pd.cut(L.full, [-1, .1, .3, .5, .7, .9, 1]); print("\n", L.groupby("bin", observed=False).flips.agg(["size", "sum"]).to_string()); s = L[L.flips]; print("\n", s[["detector", "item", "full", *FILE, "poly", "store15", "dither16b"]].round(3).to_string(index=False)); lost = s[s.full > .5]; print(f"\nflags lost: {len(lost)}, of which scored 0.7 or less: {int((lost.full <= .7).sum())}")
    if not trial: R.to_csv(M.ROOT / "results/stage_f_changes.csv", index=False); P.to_csv(M.ROOT / "results/stage_f_detectors.csv", index=False); L.drop(columns="bin").to_csv(M.ROOT / "results/stage_f_scores.csv", index=False)


if __name__ == "__main__":
    do, n = sys.argv[1], sys.argv[2:]; summary(bool(n)) if do == "summary" else mp3() if do == "mp3" else run(do, int(n[0]) if n else None)
