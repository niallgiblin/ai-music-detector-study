"""Test material: finished clips, 120 s medleys and mixes. Same source, same order, in every condition."""
import pathlib, random, functools, numpy as np, soundfile as sf, soxr, pyloudnorm
from scipy.signal import fftconvolve

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SR, LUFS, SEED, MEDLEY_S = 44100, -14.0, 20261221, 120
IR = "/Users/ng/audio/STL/Ignite/Emissary plug-in bundle/IRs/RKH 4x12 V30 SHR SM57 Center.wav"
TONES = ["clean", "crunch", "high"]
CONDS = ["di"] + [f"{k}_{t}" for k in ("conv", "nam", "rig") for t in TONES] + ["codec_encodec"]


def loudness(x):
    return pyloudnorm.Meter(SR).integrated_loudness(x)


def normalise(x, target=LUFS):
    return (x * 10 ** ((target - loudness(x)) / 20)).astype(np.float32)


@functools.lru_cache(None)
def _ir():
    h, sr = sf.read(IR, dtype="float32", always_2d=True)
    h = soxr.resample(h[:, 0], sr, 48000, quality="VHQ")
    return h / np.sqrt((h ** 2).sum())


def finish(cond, i):
    """Raw amp output -> cab (if the capture has none) -> 44.1 kHz -> -14 LUFS."""
    if cond == "di":
        x, sr = sf.read(DATA / "egdb_di" / f"{i}.wav", dtype="float32")
        x = soxr.resample(soxr.resample(x, sr, 48000, quality="VHQ"), 48000, SR, quality="VHQ")   # same resampling path as the rest
    else:
        x, sr = sf.read(DATA / "amp_raw" / cond / f"{i}.wav", dtype="float32")
        if cond.startswith(("conv_", "nam_")):
            x = fftconvolve(x, _ir())[: len(x)]
        if sr != SR:
            x = soxr.resample(x, sr, SR, quality="VHQ")
    return normalise(x - x.mean())


def clip(cond, i):
    return sf.read(DATA / "final" / cond / f"{i}.wav", dtype="float32")[0]


@functools.lru_cache(None)
def medley_plan():
    """Disjoint groups of EGDB clips, each at least 120 s long. Own takes (ids from 1001) are clip-level only."""
    ids = sorted(int(p.stem) for p in (DATA / "egdb_di").glob("*.wav") if int(p.stem) < 1000)
    random.Random(SEED).shuffle(ids)
    plan, cur, dur = [], [], 0.0
    for i in ids:
        cur.append(i); dur += sf.info(DATA / "egdb_di" / f"{i}.wav").duration - 0.05
        if dur >= MEDLEY_S + 1:
            plan.append(tuple(cur)); cur, dur = [], 0.0
    return plan


def medley(cond, k):
    fade = np.linspace(0, 1, int(0.01 * SR), dtype=np.float32); parts = []
    for i in medley_plan()[k]:
        x = clip(cond, i).copy(); x[: len(fade)] *= fade; x[-len(fade):] *= fade[::-1]; parts.append(x)
    return normalise(np.concatenate(parts)[: MEDLEY_S * SR])


def songs(folder="musdb"):
    return sorted(p.name for p in (DATA / folder).iterdir() if len(list(p.glob("*.wav"))) == 3)


@functools.lru_cache(4)
def backing(song):
    """Human drums + bass + vocals, 20-140 s in, mono. Files are truncated downloads, so read raw PCM."""
    tot = np.zeros(MEDLEY_S * SR); home = next(d for d in ("musdb", "musdb_train") if (DATA / d / song).exists())
    for s in ("drums", "bass", "vocals"):
        raw = (DATA / home / song / f"{s}.wav").read_bytes(); at = raw.index(b"data") + 8
        pcm = np.frombuffer(raw[at: at + (len(raw) - at) // 4 * 4], "<i2").reshape(-1, 2)[20 * SR: 140 * SR]
        tot[: len(pcm)] += pcm.mean(1) / 32768                    # stems can differ by a sample, and one song is short
    return normalise(tot)


def mix(song, cond, k, level):
    g = medley(cond, k)
    return normalise(backing(song) + g * 10 ** (level / 20))
