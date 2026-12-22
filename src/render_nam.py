"""Dry DI -> NAM A2 capture (full-size submodel), 48 kHz, with NAM's official C++ engine.

    NAM_RENDER=/path/to/render python src/render_nam.py <condition> <model.nam> [n_clips]
Build `render` from github.com/sdatkinson/NeuralAmpModelerCore (commit 98e6836).
"""
import sys, os, pathlib, subprocess, tempfile, numpy as np, soundfile as sf, soxr

ROOT = pathlib.Path(__file__).resolve().parents[1]
cond, model = sys.argv[1:3]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
out = ROOT / "data" / "amp_raw" / cond; out.mkdir(parents=True, exist_ok=True)
files = sorted((ROOT / "data" / "egdb_di").glob("*.wav"), key=lambda p: int(p.stem))[:limit]
with tempfile.TemporaryDirectory() as tmp:
    for f in files:
        x, sr = sf.read(f, dtype="float32")
        x = soxr.resample(x, sr, 48000, quality="VHQ")
        sf.write(f"{tmp}/in.wav", x, 48000, subtype="FLOAT")
        subprocess.run([os.environ["NAM_RENDER"], "--slim", "1.0", model, f"{tmp}/in.wav", f"{tmp}/out.wav"], check=True, capture_output=True)
        y, sr2 = sf.read(f"{tmp}/out.wav", dtype="float32")
        assert sr2 == 48000 and abs(len(y) - len(x)) <= 64 and np.isfinite(y).all() and y.std() > 1e-5, f
        sf.write(out / f.name, y[: len(x)], 48000, subtype="FLOAT")
print(f"{cond}: {len(files)} files from {pathlib.Path(model).name}", flush=True)
