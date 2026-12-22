"""Render the human vocals of the `voice` set again. Run under .venv-b, from anywhere.

    .venv-b/bin/python src/render_voice.py bigvgan      the untouched vocal, mel spectrogram -> BigVGAN v2 44 kHz (NVIDIA, MIT)
    .venv-b/bin/python src/render_voice.py seedvc       Seed-VC singing conversion (GPL-3.0, research use only) to the voice of the next song in the list, same BigVGAN at the end
Writes data/stage_b/voice/<song>/{bigvgan,seedvc}.wav, 44.1 kHz mono.
"""
import sys, os, time, pathlib, types
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]; V = ROOT / "data/stage_b/voice"; kind = sys.argv[1]; num = [int(q) for q in sys.argv[2:] if q.isdigit()]; limit = num[0] if num else None; STEPS = num[1] if len(num) > 1 else 10
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1"); os.chdir(ROOT / "data/stage_b/third_party/seed-vc"); sys.path.insert(0, os.getcwd())
import soundfile as sf, torch

DEV = "mps"; songs = sorted(p.name for p in V.iterdir() if p.is_dir()); CHECK = "--check" in sys.argv                          # every sixth song, saved apart: to compare step counts
OUT = ROOT / f"data/stage_b/voice_{STEPS}steps" if CHECK else V; todo = [g for g in (songs[::6] if CHECK else songs) if not (OUT / g / f"{kind}.wav").exists()][:limit]
MEL = dict(n_fft=2048, win_size=2048, hop_size=512, num_mels=128, sampling_rate=44100, fmin=0, fmax=None, center=False)


def faster_filters():
    """BigVGAN filters every channel with the same short kernel, as a grouped convolution. Apple GPUs are slow at those; a one-channel 2-D convolution gives the same numbers."""
    import torch.nn.functional as F, modules.bigvgan.alias_free_activation.torch.resample as R, modules.bigvgan.alias_free_activation.torch.filter as L

    def up(self, x):
        x = F.pad(x, (self.pad, self.pad), mode="replicate"); y = self.ratio * F.conv_transpose2d(x[:, None], self.filter[None], stride=(1, self.stride))[:, 0]; return y[..., self.pad_left: -self.pad_right]

    def low(self, x):
        if self.padding: x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return F.conv2d(x[:, None], self.filter[None], stride=(1, self.stride))[:, 0]
    R.UpSample1d.forward = up; L.LowPassFilter1d.forward = low


def save(g, y): (OUT / g).mkdir(parents=True, exist_ok=True); sf.write(OUT / g / f"{kind}.wav", np.asarray(y, np.float32), 44100, subtype="FLOAT")


if "--slow-filters" not in sys.argv: faster_filters()
if kind == "bigvgan":
    from modules.bigvgan import bigvgan; from modules.audio import mel_spectrogram
    m = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_44khz_128band_512x", use_cuda_kernel=False); m.remove_weight_norm(); m = m.eval().to(DEV)
    for k, g in enumerate(todo):
        t = time.time(); x = torch.from_numpy(sf.read(V / g / "vocals.wav", dtype="float32")[0]); s = .95 / float(x.abs().max().clamp_min(1e-6)); parts = []
        with torch.no_grad(): z = mel_spectrogram((x * s)[None], **MEL); parts = [m(z[:, :, i:i + 1300].to(DEV))[0, 0].cpu().numpy() for i in range(0, z.shape[2], 1300)]
        save(g, np.concatenate(parts) / s); print(f"{k + 1}/{len(todo)} {g} {time.time() - t:.1f}s", flush=True)
else:
    import inference as I
    a = types.SimpleNamespace(fp16=False, f0_condition=True, checkpoint=None, config=None, diffusion_steps=STEPS, length_adjust=1.0, inference_cfg_rate=.7, auto_f0_adjust=False, semi_tone_shift=0, output=str(ROOT / "data/stage_b/vc_tmp"))
    loaded = list(I.load_models(a)); pitch = loaded[2]; loaded[2] = lambda *q, **k: pitch(*q, **k).astype(np.float32)      # Apple GPUs have no 64-bit floats
    I.load_models = lambda _: loaded                                                  # main() reloads everything for each file otherwise
    tmp = ROOT / "data/stage_b/vc_tmp"; tmp.mkdir(exist_ok=True)

    def reference(g, sec=10):
        """The 10 s with most singing. The model's window is 30 s including the reference, so a long one would chop the song into 5 s pieces."""
        x = sf.read(V / g / "vocals.wav", dtype="float32")[0]; e = np.convolve((x[: len(x) // 44100 * 44100].reshape(-1, 44100) ** 2).mean(1), np.ones(sec), "valid"); i = int(e.argmax()) * 44100
        sf.write(tmp / "reference.wav", x[i: i + sec * 44100], 44100, subtype="FLOAT"); return str(tmp / "reference.wav")
    for k, g in enumerate(todo):
        t = time.time(); ref = songs[(songs.index(g) + 1) % len(songs)]; torch.manual_seed(0); np.random.seed(0); a.source, a.target = str(V / g / "vocals.wav"), reference(ref); got = []
        I.torchaudio.save = lambda path, wav, sr: got.append(wav.squeeze().numpy())
        I.main(a); save(g, got[0]); print(f"{k + 1}/{len(todo)} {g} -> voice of {ref} {time.time() - t:.1f}s", flush=True)
print(kind, "DONE")
