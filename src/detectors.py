"""The detectors. Each takes a mono 44.1 kHz float array and returns P(AI).

SpecTTTra: published SONICS weights. Fourier: own implementation of Afchar et al. 2025
(average spectrum -> subtract its lower envelope -> logistic regression on what sticks out).
"""
import pathlib, subprocess, functools
import numpy as np, soxr, torch
from scipy import signal, interpolate, ndimage

ROOT = pathlib.Path(__file__).resolve().parents[1]
SR = 44100
N_FFT = 1 << 14


# ---------- shared input format ----------
def to_sonics_format(x, sr=SR):
    """16 kHz mono MP3 and back: the format the SONICS AI songs ship in (LAME VBR, about 35 kbps)."""
    x = soxr.resample(np.asarray(x, np.float32), sr, 16000, quality="VHQ") if sr != 16000 else np.asarray(x, np.float32)
    peak = max(1.0, float(np.abs(x).max()) / 0.99)
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-", "-c:a", "libmp3lame", "-q:a", "4", "-f", "mp3", "-"],
                         input=(x / peak).tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-f", "mp3", "-i", "-", "-f", "f32le", "-ar", "16000", "-ac", "1", "-"],
                         input=enc, capture_output=True, check=True).stdout
    return np.frombuffer(dec, np.float32) * peak, len(enc) * 8 / (len(x) / 16000)


# ---------- SpecTTTra ----------
SPEC = {"spec_a120": ("alpha", 120), "spec_g120": ("gamma", 120), "spec_a5": ("alpha", 5), "spec_g5": ("gamma", 5)}


@functools.lru_cache(None)
def _spec(name, device):
    from sonics import HFAudioClassifier
    kind, sec = SPEC[name]
    return HFAudioClassifier.from_pretrained(f"awsaf49/sonics-spectttra-{kind}-{sec}s", strict=True).to(device).eval()


def spec_scores(name, x16, device="cpu", batch=16):
    """P(AI) for every full window. 120 s models use one window, placed as in the SONICS test code (3/4 in)."""
    n = SPEC[name][1] * 16000
    if SPEC[name][1] == 120:
        x16 = x16 if len(x16) >= n else np.pad(x16, (0, n - len(x16)))
        i = int((len(x16) - n) / 4 * 3); wins = x16[None, i:i + n]
    else:
        wins = np.stack([x16[i:i + n] for i in range(0, max(1, len(x16) - n + 1), n)]) if len(x16) >= n else np.pad(x16, (0, n - len(x16)))[None]
    out = []
    with torch.no_grad():
        for b in range(0, len(wins), batch):
            out.append(torch.sigmoid(_spec(name, device)(torch.from_numpy(wins[b:b + batch].copy()).to(device))).float().cpu().numpy().ravel())
    return np.concatenate(out)


# ---------- Fourier fingerprint ----------
# 16 kHz LAME MP3 (-q:a 4) places a brickwall low-pass cliff at ~7.26 kHz; stopping at 7 kHz avoids that cliff artifact.
BANDS = {"fourier_codec": (44100, 5000, 16000), "fourier_sonics": (16000, 1000, 7000)}


def fingerprint(x, sr, fmin, fmax, floor_db=-45.0, max_db=5.0, env_hz=27.0):
    _, _, S = signal.stft(x, sr, window="hann", nperseg=N_FFT, noverlap=N_FFT // 2, boundary=None, padded=False, scaling="spectrum")
    P = np.abs(S) ** 2 * (N_FFT / 2) ** 2                       # un-normalised power, as torch.stft gives
    avg = (10 * np.log10(np.clip(P, 1e-10, 1e6))).mean(1)       # mean of dB, over time
    f = np.linspace(0, sr / 2, len(avg)); keep = (f > fmin) & (f < fmax); c = avg[keep]
    win = max(10, int(round(env_hz / (sr / N_FFT))))            # consistent ~27 Hz window (10 bins at 44.1 kHz, 28 at 16 kHz)
    w = np.lib.stride_tricks.sliding_window_view(c, win)        # lower envelope: local minima, then a smooth curve
    idx = np.unique(np.r_[0, w.argmin(1) + np.arange(len(w)), len(c) - 1])
    env = np.clip(interpolate.interp1d(idx, c[idx], kind="quadratic")(np.arange(len(c))), floor_db, None)
    fp = np.clip(c - env, 0, max_db)
    return (fp / (1e-6 + fp.max())).astype(np.float32), f[keep]


@functools.lru_cache(None)
def _fourier(name):
    d = np.load(ROOT / "results" / "models" / f"{name}.npz")
    return d["w"], float(d["b"])


def fourier_score(name, fp):
    w, b = _fourier(name)
    return float(1 / (1 + np.exp(-np.clip(fp @ w + b, -500, 500))))
