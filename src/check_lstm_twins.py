"""How close is each LSTM copy to the amp it copies, on real playing? Same measure as check_twins.py, taken after cabinet and level match, 60 clips a tone. Writes results/stage_b/check_lstm_twins.csv"""
import numpy as np, pandas as pd, soundfile as sf
import material as M, stage_b_material as S

rows = []
for t in M.TONES:
    d = S.B / "final" / f"lstm_{t}"
    if len(list(d.glob("*.wav"))) < 240: print(t, "not finished"); continue
    for i in range(1, 241, 4):
        a = sf.read(M.DATA / "final" / f"conv_{t}" / f"{i}.wav")[0]
        for kind, p in (("lstm", d), ("nam", M.DATA / "final" / f"nam_{t}")):
            b = sf.read(p / f"{i}.wav")[0]; n = min(len(a), len(b)); u, w = a[4410:n], b[4410:n]

            def err(k): x, y = u[10:-10], w[10 + k: len(w) - 10 + k]; g = (x @ y) / (y @ y); return ((x - g * y) ** 2).sum() / (x ** 2).sum()
            rows.append((t, kind, i, min(err(k) for k in range(-8, 9))))
r = pd.DataFrame(rows, columns=["tone", "copy", "clip", "esr"]); r.to_csv(M.ROOT / "results/stage_b/check_lstm_twins.csv", index=False)
print(r.groupby(["tone", "copy"]).esr.agg(["size", "median", "max"]).round(5).to_string())
