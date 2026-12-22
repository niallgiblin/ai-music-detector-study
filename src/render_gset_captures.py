"""GuitarSet solos through the NAM and LSTM copies of Emissary crunch (same drive level as render_guitarset.py). Writes data/stage_b/guitarset/raw/<take>__{nam,lstm}_crunch.wav

    python src/render_gset_captures.py nam|lstm|check        check: this NAM route against the study's C++ renders on EGDB clips
NAM runs in the official Python package here, not in the C++ engine used for the main study, so nothing has to be compiled.
"""
import sys, json
import numpy as np, soundfile as sf, soxr, torch
import material as M, stage_b_material as S


def load_nam(tone):
    from nam.models import init_from_nam
    d = json.loads((M.DATA / f"nam_models/matched_{tone}.nam").read_text()); sub = max(d["config"]["submodels"], key=lambda s: len(s["model"]["weights"])); return init_from_nam(sub["model"]).eval()      # full-size submodel, as --slim 1.0


def run_nam(m, x, block=480000):
    """Long clips in blocks, each with the model's own history in front."""
    r = m.receptive_field - 1; z = torch.from_numpy(np.r_[np.zeros(r, np.float32), x]); out = []
    with torch.no_grad():
        for i in range(0, len(x), block): out.append(m(z[i: i + block + r][None], pad_start=False)[0].numpy())
    return np.concatenate(out)[: len(x)]


if __name__ == "__main__":
    kind = sys.argv[1]; torch.set_num_threads(3)
    if kind == "check":
        m = load_nam("crunch")
        for i in (3, 77, 150):
            x, sr = sf.read(M.DATA / "egdb_di" / f"{i}.wav", dtype="float32"); y = run_nam(m, soxr.resample(x, sr, 48000, quality="VHQ")); t = sf.read(M.DATA / "amp_raw/nam_crunch" / f"{i}.wav", dtype="float32")[0]; n = min(len(y), len(t))
            print("clip", i, "difference from the C++ render, dB below signal:", round(10 * np.log10((t[9600:n] ** 2).sum() / max(1e-20, ((t[9600:n] - y[9600:n]) ** 2).sum())), 1))
        sys.exit()
    G = S.B / "guitarset"; gain = float((G / "gain.txt").read_text()); fs = sorted((G / "di").glob("*_solo_mix.wav")); xs = []
    for f in fs: x, sr = sf.read(f, dtype="float32"); xs.append(soxr.resample(x * gain, sr, 48000, quality="VHQ").astype(np.float32))
    if kind == "nam":
        m = load_nam("crunch"); ys = (run_nam(m, x) for x in xs)
    else:
        torch.backends.mkldnn.enabled = False; m, g, look = S.load_lstm("crunch"); ys = (y[look:] * g for y in S.render_lstm(m, [np.r_[x, np.zeros(look, np.float32)] for x in xs]))
    for f, x, y in zip(fs, xs, ys): sf.write(G / "raw" / f"{f.stem}__{kind}_crunch.wav", y[: len(x)], 48000, subtype="FLOAT")
    print(kind, "gset DONE", len(fs))
