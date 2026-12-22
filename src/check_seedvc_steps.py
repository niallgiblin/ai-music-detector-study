"""Seed-VC ran at 10 diffusion steps to save time. Is its strong comb a result of that? Nine songs (every sixth) again at 30 steps. Writes results/stage_b/check_seedvc_steps.csv

First: .venv-b/bin/python src/render_voice.py seedvc 99 30 --check
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, soundfile as sf
from scipy import signal
import material as M, stage_b_material as S
from whyflagged import diagnostics as W

rd = lambda p: sf.read(p, dtype="float32")[0]; rows = []
for p in sorted((S.B / "voice_30steps").glob("*/seedvc.wav")):
    g = p.parent.name; home = S.B / "voice" / g; v, rest = rd(home / "vocals.wav"), rd(home / "rest.wav")
    for name, x in (("original", v), ("10 steps", rd(home / "seedvc.wav")), ("30 steps", rd(p))):
        x = S.rms_match(np.pad(x, (0, max(0, len(v) - len(x))))[: len(v)], v); f, P = signal.welch(x, M.SR, nperseg=4096); tot = P[f < 16000].sum(); hf = {f"level_{a}_{b}k_db": round(float(10 * np.log10(P[(f >= a * 1000) & (f < b * 1000)].sum() / tot)), 2) for a, b in ((5, 8), (8, 12), (12, 16))}
        for where, y in (("vocal", x), ("mix", x + rest)): c = W.measure(M.normalise(y)[:, None], M.SR)["comb"]; rows.append(dict(song=g, version=name, where=where, label=c["label"] if c else "not testable", z_decoder=c["z_decoder"] if c else np.nan, **hf))
d = pd.DataFrame(rows); d.to_csv(M.ROOT / "results/stage_b/check_seedvc_steps.csv", index=False); d["found"] = d.label == "upsampler_44k1"
print(d.groupby(["where", "version"], sort=False).agg(n=("found", "size"), found=("found", "sum"), z=("z_decoder", "median"), hf_5_8=("level_5_8k_db", "median"), hf_8_12=("level_8_12k_db", "median"), hf_12_16=("level_12_16k_db", "median")).round(2).to_string())
