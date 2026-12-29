"""Stage G (STAGE_G_PROTOCOL.md): do nine open detectors and WhyFlagged catch DiffRhythm, YuE, later Udio and ACE-Step 1.5?

    python src/stage_g.py fast [set]...     eight detectors and WhyFlagged -> results/stage_g/fast.csv
    python src/stage_g.py ast [set]...      the 60 s transformer -> results/stage_g/ast.csv
    python src/stage_g.py summary           results/stage_g_generators.csv
Songs come from src/pull_generators.py and src/render_acestep15.py. Both runs continue where they stopped. Do not run them at the same time: they share the GPU and get slower.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soxr
import material as M, detectors as D

DIR, OUT = M.DATA / "stage_g", M.ROOT / "results/stage_g"; WORKERS = int(os.environ.get("WORKERS", 4)); SETS = ("diffrhythm", "yue", "udio_v1_5", "udio_2025", "acestep_1_5")
SPEC = ("spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean"); DET = (*SPEC, "fourier_codec", "fourier_sonics", "cepstral_codec", "lofcz", "ast60")
KNOWN = {"diffrhythm": ("upsampler_44k1",), "udio_v1_5": ("upsampler_48k",), "udio_2025": ("upsampler_48k",)}          # the label that names the decoder correctly, where WhyFlagged has one


def song(a):
    """One song in one length, built as in Stage D but kept in full precision. -> row, 16 kHz audio for SpecTTTra (with and without MP3) or for the transformer"""
    import stage_d_score as Q, stage_b_score as B, cepstral as K; from whyflagged import diagnostics as W
    cond, path, sec, ast = a; x, raw, sr, native = Q.build(("file", str(path), sec)); x16 = soxr.resample(x, M.SR, 16000, quality="VHQ"); r = dict(cond=cond, item=path.stem, window=sec, seconds=round(native, 1), rate=sr)
    if ast: n = 960000; y = Q.loop(x16, n); i = max(0, (len(y) - n) // 2); return r, {"": y[i: i + n].astype(np.float32)}
    m = D.to_sonics_format(x)[0].astype(np.float32); f = D.fingerprint(x, *D.BANDS["fourier_codec"])[0]; c = (w := W.measure(raw, sr))["comb"] or {}; cut = w["cutoff"] or {}
    r |= dict(fourier_codec=D.fourier_score("fourier_codec", f), cepstral_codec=float(K.cepstral_score_fp("cepstral_codec", f)[0]), fourier_sonics=D.fourier_score("fourier_sonics", D.fingerprint(m, *D.BANDS["fourier_sonics"])[0]), fourier_sonics_nomp3=D.fourier_score("fourier_sonics", D.fingerprint(x16, *D.BANDS["fourier_sonics"])[0]), lofcz=B.lofcz(x16), lofcz_mp3=B.lofcz(m),
              label=c.get("label", "not testable"), channel=c.get("channel", ""), spacing_hz=c.get("spacing_hz"), z_decoder=c.get("z_decoder"), z_other=c.get("z_other"), other_hz=c.get("other_hz"), cutoff_hz=cut.get("hz")); return r, {"": m, "_nomp3": x16.astype(np.float32)}


def run(which, sets, folder=DIR, out=OUT, windows=(120, 30)):
    import stage_d_score as Q
    ast = which == "ast"; f = out / f"{which}.csv"; out.mkdir(parents=True, exist_ok=True); t = time.time(); done = set(map(tuple, pd.read_csv(f, dtype={"item": str})[["cond", "item", "window"]].values)) if f.exists() else set()
    J = [(c, p, s, ast) for c in sets for p in sorted((folder / c).glob("*.*")) if p.suffix in (".mp3", ".wav", ".flac") for s in windows if (c, p.stem, s) not in done]
    if ast: import stage_b_score as B
    with ProcessPoolExecutor(WORKERS) as ex:
        it, q = iter(J), deque(); [q.append(ex.submit(song, j)) for _, j in zip(range(WORKERS + 2), it)]; k = 0
        while q:
            r, audio = q.popleft().result(); [q.append(ex.submit(song, j)) for _, j in zip(range(1), it)]
            if ast: r["ast60"] = B.ast60(audio[""])
            else:
                for tag, y in audio.items():
                    for d in SPEC: r[d.removesuffix("_mean") + tag + ("_mean" if d.endswith("_mean") else "")] = float(D.spec_scores(d.removesuffix("_mean"), Q.loop(y, 1920000 if d.endswith("120") else 80000), "mps").mean())
            pd.DataFrame([r]).to_csv(f, mode="a", header=not f.exists(), index=False); k += 1
            if k % 50 == 0 or k == len(J): print(which, f"{k}/{len(J)}", f"{time.time() - t:.0f}s", flush=True)
    print(which, "DONE", f"{time.time() - t:.0f}s", flush=True)


def summary():
    from statsmodels.stats.proportion import proportion_confint
    t = pd.read_csv(OUT / "fast.csv", dtype={"item": str})
    if (OUT / "ast.csv").exists(): t = t.merge(pd.read_csv(OUT / "ast.csv", dtype={"item": str})[["cond", "item", "window", "ast60"]], on=["cond", "item", "window"], how="left")
    rows = []
    for (c, w), g in t.groupby(["cond", "window"], sort=False):
        v = {d: (g[d].dropna() > .5) for d in t if d.startswith(("spec_", "fourier_", "cepstral_", "lofcz", "ast60"))} | {"wf_decoder": g.label.isin(["encodec_family", "upsampler_44k1", "upsampler_48k", "suno_family"]), "wf_correct": g.label.isin(KNOWN.get(c, ()))}
        for d, q in v.items():
            if len(q): lo, hi = proportion_confint(int(q.sum()), len(q), method="wilson"); rows.append(dict(cond=c, window=w, detector=d, n=len(q), flagged=int(q.sum()), rate=q.mean(), lo=lo, hi=hi))
    R = pd.DataFrame(rows); R.to_csv(M.ROOT / "results/stage_g_generators.csv", index=False)
    for w, g in R.groupby("window"): print(f"\n{w} s\n", g.pivot(index="detector", columns="cond", values="rate").reindex([*DET, "wf_decoder", "wf_correct"]).reindex(columns=[s for s in SETS if s in set(g.cond)]).round(2).to_string())
    print("\n", t[t.window == 120].groupby(["cond", "label", "channel"]).agg(n=("item", "size"), spacing=("spacing_hz", "median"), z=("z_decoder", "median"), other_hz=("other_hz", "median"), z_other=("z_other", "median"), cutoff=("cutoff_hz", "median")).round(2).to_string())


if __name__ == "__main__": summary() if sys.argv[1] == "summary" else run(sys.argv[1], sys.argv[2:] or SETS)
