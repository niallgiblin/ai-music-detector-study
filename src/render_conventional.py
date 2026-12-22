"""Dry DI -> conventional amp sim (raw amp output, 48 kHz, no cab yet). Run under .venv-x86.

    .venv-x86/bin/python src/render_conventional.py clean|crunch|high
"""
import sys, pathlib, numpy as np, soundfile as sf, soxr
import amps

ROOT = pathlib.Path(__file__).resolve().parents[1]
name = sys.argv[1]
out = ROOT / "data" / "amp_raw" / f"conv_{name}"; out.mkdir(parents=True, exist_ok=True)
v = amps.load(name)
files = sorted((ROOT / "data" / "egdb_di").glob("*.wav"), key=lambda p: int(p.stem))
for f in files:
    x, sr = sf.read(f, dtype="float32")
    y = amps.render(v, soxr.resample(x, sr, amps.SR, quality="VHQ"))
    sf.write(out / f"{f.stem}.wav", y, amps.SR, subtype="FLOAT")
print(f"conv_{name}: {len(files)} files", flush=True)
