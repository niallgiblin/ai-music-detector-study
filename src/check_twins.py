"""How close is each NAM twin to the amp it copies, on the real guitar clips? (error-to-signal ratio, after level match)"""
import sys, numpy as np, pandas as pd, soundfile as sf
import material as M

rows = []
for t in M.TONES:
    d = M.DATA / "amp_raw" / f"nam_{t}"
    if len(list(d.glob("*.wav"))) < 240: print(t, "not finished"); continue
    for i in range(1, 241, 4):
        if not (d / f"{i}.wav").exists(): continue
        a, b = sf.read(M.DATA / "amp_raw" / f"conv_{t}" / f"{i}.wav")[0], sf.read(d / f"{i}.wav")[0]
        n = min(len(a), len(b)); a, b = a[4800:n], b[4800:n]
        def err(k):
            u, v = a[10:-10], b[10 + k: len(b) - 10 + k]; g = (u @ v) / (v @ v); return ((u - g * v) ** 2).sum() / (u ** 2).sum(), k, g
        esr, lag, g = min(err(k) for k in range(-8, 9))              # capture latency is a few samples at most
        rows.append((t, i, lag, g, esr))
r = pd.DataFrame(rows, columns=["tone", "clip", "lag_samples", "gain", "esr"]); r.to_csv(M.ROOT / "results" / "check_twins.csv", index=False)
print(r.groupby("tone").agg(n=("esr", "size"), esr_median=("esr", "median"), esr_worst=("esr", "max"), lag=("lag_samples", "median"), gain=("gain", "median")).round(4).to_string())
