"""Stage B audio (STAGE_B_PROTOCOL.md). Slow neural renders are stored in data/stage_b; the plain DSP versions are cheap and built on demand.

    python src/stage_b_material.py voice      cut the 30 s with most singing from each song: data/stage_b/voice/<song>/{vocals,rest}.wav
    python src/stage_b_material.py lstm <tone>   dry guitar clips -> LSTM amp copy, 48 kHz
"""
import sys, json, functools
import numpy as np, soundfile as sf, soxr
from scipy import signal
import material as M

B = M.DATA / "stage_b"; SR = M.SR


def stem(song, names):
    """Human stems of one song, 20-140 s, mono, at their own level."""
    home = next(d for d in ("musdb", "musdb_train") if (M.DATA / d / song).exists()); tot = np.zeros(120 * SR, np.float32)
    for s in names:
        raw = (M.DATA / home / song / f"{s}.wav").read_bytes(); at = raw.index(b"data") + 8
        pcm = np.frombuffer(raw[at: at + (len(raw) - at) // 4 * 4], "<i2").reshape(-1, 2)[20 * SR: 140 * SR]; tot[: len(pcm)] += pcm.mean(1) / 32768
    return tot


# ---------- plain DSP ----------
def sampler_12bit(x):
    """Classic sampler: 26.04 kHz, 12 bits, and each sample simply held until the next, so mirror images above 13 kHz stay in."""
    y = soxr.resample(x, SR, 26040, quality="HQ"); p = max(1e-6, float(np.abs(y).max())); y = np.round(y / p * 2047) / 2047 * p
    up = 48 * SR // 12                                             # hold on a fine grid, then return to 44.1 kHz with a proper filter
    i = np.minimum((np.arange(int(len(x) * up / SR)) * 26040 / up).astype(np.int64), len(y) - 1); return soxr.resample(y[i].astype(np.float32), up, SR, quality="HQ")[: len(x)]


def channel_vocoder(x, bands=24):
    """Not neural: the voice's level in 24 bands drives the same bands of a sawtooth chord."""
    t = np.arange(len(x)) / SR; car = sum(signal.sawtooth(2 * np.pi * f * t) for f in (110.0, 164.81, 220.0, 277.18)).astype(np.float32); car += .15 * np.random.default_rng(0).normal(size=len(x)).astype(np.float32)
    e = np.geomspace(90, 14000, bands + 1); low = signal.butter(2, 40, fs=SR, output="sos"); out = np.zeros(len(x), np.float32)
    for a, b in zip(e[:-1], e[1:]):
        s = signal.butter(3, [a, b], "bandpass", fs=SR, output="sos"); out += (signal.sosfilt(s, car) * np.maximum(0, signal.sosfilt(low, np.abs(signal.sosfilt(s, x))))).astype(np.float32)
    return out


@functools.lru_cache(1)
def held_chord(n):
    """A sustained band-limited sawtooth chord (A, C#, E), the texture Stage A found in human songs with regular combs."""
    t = np.arange(n) / SR; y = np.zeros(n, np.float32)
    for f in (110.0, 138.59, 164.81):
        for k in range(1, int(18000 // f) + 1): y += (np.sin(2 * np.pi * f * k * t + k) / k).astype(np.float32)
    return y                                                      # same chord for every song, so built once per process


def rms_match(y, x): return y * float(np.sqrt((x ** 2).mean() / max(1e-12, (y ** 2).mean())))


def dsp(song, kind):
    if kind == "channel_vocoder":
        v = stem(song, ("vocals",)); return M.normalise(stem(song, ("drums", "bass")) + rms_match(channel_vocoder(v), v))
    x = M.backing(song)
    if kind == "untouched": return x
    if kind == "sampler_12bit": return M.normalise(sampler_12bit(x))
    if kind == "hard_clip": return M.normalise(np.clip(x / np.abs(x).max() * 2.0, -1, 1))       # +6 dB into the ceiling
    if kind == "held_chord": return M.normalise(x + M.normalise(held_chord(len(x))) * 10 ** (-9 / 20))
    raise ValueError(kind)


DSP = ("untouched", "sampler_12bit", "channel_vocoder", "hard_clip", "held_chord")


# ---------- guitar through the LSTM copies ----------
def finish(raw): return M.normalise((y := soxr.resample(signal.fftconvolve(raw, M._ir())[: len(raw)], 48000, SR, quality="VHQ")) - y.mean())       # as material.finish


@functools.lru_cache(8)
def lstm_medley(cond, k):
    fade = np.linspace(0, 1, int(0.01 * SR), dtype=np.float32); parts = []
    for i in M.medley_plan()[k]:
        x = sf.read(B / "final" / cond / f"{i}.wav", dtype="float32")[0].copy(); x[: len(fade)] *= fade; x[-len(fade):] *= fade[::-1]; parts.append(x)
    return M.normalise(np.concatenate(parts)[: M.MEDLEY_S * SR])


def lstm_mix(song, cond, k): return M.normalise(M.backing(song) + (lstm_medley(cond, k) if cond.startswith("lstm") else M.medley(cond, k)))


def render_lstm(model, xs, dev="cpu", block=48000):
    """Several clips at once: pad to one length, run in blocks and carry the state."""
    import torch
    n = max(map(len, xs)); X = torch.from_numpy(np.stack([np.pad(x, (0, n - len(x))) for x in xs])[..., None]); out, s = [], None
    with torch.no_grad():
        for i in range(0, n, block): y, s = model(X[:, i:i + block].to(dev), s); out.append(y[..., 0].cpu())
    y = torch.cat(out, 1).numpy(); return [q[: len(x)] for q, x in zip(y, xs)]


def load_lstm(tone):
    import torch, train_lstm as L
    d = torch.load(B / "lstm" / f"{tone}.pt", weights_only=True); m = L.Amp(d["hidden"]); m.load_state_dict(d["state"]); return m.eval(), d["gain"], d["look"]


if __name__ == "__main__":
    if sys.argv[1] == "voice":
        start = {}
        for song in M.songs():
            v, r = stem(song, ("vocals",)), stem(song, ("drums", "bass")); e = np.convolve((v[: len(v) // SR * SR].reshape(-1, SR) ** 2).mean(1), np.ones(30), "valid"); i = start[song] = int(e.argmax()) * SR
            o = B / "voice" / song; o.mkdir(parents=True, exist_ok=True); sf.write(o / "vocals.wav", v[i: i + 30 * SR], SR, subtype="FLOAT"); sf.write(o / "rest.wav", r[i: i + 30 * SR], SR, subtype="FLOAT")
        (B / "voice" / "start.json").write_text(json.dumps(start, indent=1)); print("voice DONE", len(start))
    elif sys.argv[1] == "lstm":
        import torch; torch.set_num_threads(2); torch.backends.mkldnn.enabled = False; tone = sys.argv[2]; m, g, look = load_lstm(tone); o = B / "final" / f"lstm_{tone}"; o.mkdir(parents=True, exist_ok=True)
        fs = sorted((M.DATA / "egdb_di").glob("*.wav"), key=lambda p: sf.info(p).duration)
        for k in range(0, len(fs), 24):
            part = [p for p in fs[k:k + 24]]; xs = [soxr.resample(*(lambda a: (a[0], a[1], 48000))(sf.read(p, dtype="float32")), quality="VHQ") for p in part]
            for p, y in zip(part, render_lstm(m, [np.r_[x, np.zeros(look, np.float32)] for x in xs])): sf.write(o / f"{p.stem}.wav", finish(y[look:] * g), SR, subtype="FLOAT")
        print("lstm", tone, "DONE", len(list(o.glob("*.wav"))))
