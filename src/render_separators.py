"""Mel-Band RoFormer (Kim vocal model, MIT) on the 49 MUSDB test songs. Run under .venv-b.

    .venv-b/bin/python src/render_separators.py [n_songs]
Reads the same mixes as night_demucs.py, but only the 30 s window of the `voice` set. Writes data/stage_b/sep/<song>/ (raw level, mono): {vocals,novocals}.wav. Backing = mix minus vocals, as in normal use.
"""
import sys, time, json, pathlib, numpy as np, soundfile as sf, torch
from mel_band_roformer.mel_band_roformer import MelBandRoformer

ROOT = pathlib.Path(__file__).resolve().parents[1]; SR = 44100; CHUNK = 352800
CFG = dict(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8, attn_dropout=0, ff_dropout=0, flash_attn=True,
           dim_freqs_in=1025, sample_rate=SR, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2)


_scatter = torch.Tensor.scatter_add_


def scatter_add_(self, dim, index, src):
    """The Apple GPU backend has no complex scatter. Real and imaginary parts one after the other give the same sum (the model uses the return value)."""
    if not self.is_complex(): return _scatter(self, dim, index, src)
    return torch.complex(_scatter(self.real.clone(), dim, index, src.real), _scatter(self.imag.clone(), dim, index, src.imag))


torch.Tensor.scatter_add_ = scatter_add_


START = json.loads((ROOT / "data/stage_b/voice/start.json").read_text())


def stereo(song, s):
    raw = (ROOT / "data/musdb" / song / f"{s}.wav").read_bytes(); at = raw.index(b"data") + 8
    x = np.frombuffer(raw[at: at + (len(raw) - at) // 4 * 4], "<i2").reshape(-1, 2)[20 * SR: 140 * SR] / 32768; x = np.pad(x, ((0, 120 * SR - len(x)), (0, 0))).T.astype(np.float32); i = START[song]; return x[:, i:i + 30 * SR]


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download("KimberleyJSN/melbandroformer", "MelBandRoformer.ckpt", revision="ac9b0614ab3cd7f77219e18ba494dfd93956c348"); m = MelBandRoformer(**CFG); miss = m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True); m = m.to("mps").eval()
    songs = sorted(p.name for p in (ROOT / "data/final_demucs").iterdir() if (p / "sep_vocals.wav").exists()); songs = songs[: int(sys.argv[1])] if len(sys.argv) > 1 and sys.argv[1].isdigit() else songs
    step = CHUNK * 3 // 4; w = torch.hann_window(CHUNK, periodic=True) + 1e-4
    for k, song in enumerate(songs):
        o = ROOT / "data/stage_b/sep" / song
        if (o / "novocals.wav").exists(): continue
        t = time.time(); x = torch.from_numpy(sum(stereo(song, s) for s in ("drums", "bass", "vocals"))); n = x.shape[1]; pad = torch.nn.functional.pad(x, (step, CHUNK)); out = torch.zeros_like(pad); den = torch.zeros(pad.shape[1])
        with torch.no_grad(), torch.autocast("mps", torch.float16, enabled="--half" in sys.argv):
            for i in range(0, n + step, step): y = m(pad[None, :, i:i + CHUNK].to("mps")).reshape(2, -1).float().cpu(); out[:, i:i + CHUNK] += y * w; den[i:i + CHUNK] += w
        v = (out / den.clamp_min(1e-6))[:, step:step + n]; o.mkdir(parents=True, exist_ok=True)
        sf.write(o / "vocals.wav", v.mean(0).numpy(), SR, subtype="FLOAT"); sf.write(o / "novocals.wav", (x - v).mean(0).numpy(), SR, subtype="FLOAT"); print(f"{k + 1}/{len(songs)} {song} {time.time() - t:.1f}s", flush=True)
    print("roformer DONE")
