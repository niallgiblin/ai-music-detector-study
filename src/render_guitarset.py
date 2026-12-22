"""GuitarSet comping and solo takes (same player, key and tempo) through Emissary. Run under .venv-x86. Writes data/stage_b/guitarset/raw/<take>_conv_<tone>.wav, 48 kHz.

    .venv-x86/bin/python src/render_guitarset.py
"""
import pathlib, numpy as np, soundfile as sf, soxr
import amps

ROOT = pathlib.Path(__file__).resolve().parents[1] / "data/stage_b/guitarset"; out = ROOT / "raw"; out.mkdir(parents=True, exist_ok=True)
ref = np.sqrt(np.mean([np.mean(sf.read(p, dtype="float32")[0] ** 2) for p in sorted((ROOT.parents[1] / "egdb_di").glob("*.wav"))[:60]]))      # drive the amp as hard as the EGDB clips did
gain = ref / np.sqrt(np.mean([np.mean(sf.read(p, dtype="float32")[0] ** 2) for p in sorted((ROOT / "di").glob("*.wav"))])); (ROOT / "gain.txt").write_text(str(gain))
for tone, kind in (("clean", "comp"), ("crunch", "solo")):
    v = amps.load(tone); fs = sorted((ROOT / "di").glob(f"*_{kind}_*.wav")) or sorted((ROOT / "di").glob(f"*_{kind}*.wav"))
    for f in fs:
        x, sr = sf.read(f, dtype="float32"); sf.write(out / f"{f.stem}__conv_{tone}.wav", amps.render(v, soxr.resample(x * gain, sr, amps.SR, quality="VHQ")), amps.SR, subtype="FLOAT")
    print(kind, tone, len(fs), flush=True)
