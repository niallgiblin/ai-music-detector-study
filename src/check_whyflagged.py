"""Does the comb attribution of the WhyFlagged tool hold on audio it was not tuned on?

    python src/check_whyflagged.py codec      FMA test songs and MUSDB sections through EnCodec 48k, cached in data/stage_c (slow, once)
    python src/check_whyflagged.py            everything: results/whyflagged_validation.csv, whyflagged_validation_items.csv, whyflagged_sections.csv
    python src/check_whyflagged.py add        measures only the kinds of audio missing from the items table. Not after a change of the rules!
Its rules against held chords (SHARE) were chosen on MUSDB songs with an A major chord and on FMA test songs with random chords. The "new" chord rows use other songs and other random chords.
The Suno label (24 Dec 2026) was chosen on Stage D's 120 Suno songs, with the other development sets as counter-examples. The v3-v4 songs and the 90 new v4.5-v5.5 songs come from src/check_suno.py and were first measured after the rule was fixed.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, zlib
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, soundfile as sf
import material as M
from whyflagged import diagnostics as W, findings as F

C = M.DATA / "stage_c"; SR = M.SR; fma = lambda s="test": sorted((M.DATA / "fma" / s).glob("*.mp3"))
CHORDS = {"note": (0,), "fifth": (0, 7), "major": (0, 4, 7), "minor": (0, 3, 7), "sus4": (0, 5, 7), "seventh": (0, 4, 7, 10)}


def random_chord(n, seed):
    """Held synth chord: random root (C2-C4), type, waveform and tuning, each voice up to 8 cents off."""
    g = np.random.default_rng(seed); kind = str(g.choice(list(CHORDS))); wave = str(g.choice(["saw", "square"])); root = int(g.integers(36, 61)); tune = g.uniform(-30, 30); t = np.arange(n) / SR; y = np.zeros(n)
    for v in CHORDS[kind]:
        f = 440 * 2 ** ((root + v - 69 + (tune + g.uniform(-8, 8)) / 100) / 12); S = np.zeros(32769, complex); k = np.arange(1, int(18000 // f) + 1); S[k] = np.where((wave == "saw") | (k % 2 == 1), 1 / k, 0)
        table = np.fft.irfft(S * -1j) * 32768; y += np.interp((f * t + g.uniform()) % 1, np.arange(65537) / 65536, np.r_[table, table[0]])        # one cycle, harmonics up to 18 kHz, read at the note's speed
    return M.normalise(y.astype(np.float32)), f"{kind} {wave} {root}"


def read(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)[:2] if not str(p).endswith(".mp3") else W.load(p)[:2]; return x, sr


def job(a):
    name, truth, how, p = a
    if how in ("mix", "whole"): x, sr = M.backing(p), SR
    elif how == "stereo_mix":
        home = next(d for d in ("musdb", "musdb_train") if (M.DATA / d / p).exists())
        x = sum(sf.read(M.DATA / home / p / f"{s}.wav", dtype="float32", start=20 * SR, frames=120 * SR)[0] for s in ("drums", "bass", "vocals")); sr = SR
    elif how == "mp3_48k": import check_suno as K; x, sr = K.as_mp3(p)
    elif how == "stage_b": import stage_b_score as Q; x, sr = Q.build(p), SR
    elif how == "chord":
        x, sr = read(p); m = M.normalise(W.to_analysis_rate(x, sr).astype(np.float32)); sr = SR; x = m + random_chord(len(m), zlib.crc32(p.stem.encode()))[0] * 10 ** (-9 / 20)
    else: x, sr = read(p)
    r = W.measure(x[:, None] if x.ndim == 1 else x, sr); c = r["comb"]
    if how in ("section", "whole"):
        out = F.spans(r["timeline"]); hit = [q for q in out if q[0] < 75 and q[1] > 45]
        return dict(song=p if isinstance(p, str) else p.stem, coded=how == "section", found=bool(hit), extra=len(out) - (len(hit) if how == "section" else 0), start_s=hit[0][0] if hit else np.nan, end_s=hit[-1][1] if hit else np.nan)
    return dict(audio=name, truth=truth, item=p if isinstance(p, str) else p[1] if isinstance(p, tuple) else p.parent.name if p.stem in ("vocals", "bigvgan", "sep_vocals", "sep_novocals") else p.stem, **({k: c[k] for k in ("label", "spacing_hz", "z_decoder", "z_hardware", "z_other")} if c else dict(label="not testable")))


def codec():
    import build as B
    for d in ("section", "fma_encodec48"): (C / d).mkdir(parents=True, exist_ok=True)
    for g in M.songs()[:16] + M.songs("musdb_train")[:16]:
        if (C / "section" / f"{g}.wav").exists(): continue
        x = M.backing(g).copy(); y = B.roundtrip("encodec", [x[45 * SR: 75 * SR]])[0]; x[45 * SR: 75 * SR] = y[: 30 * SR]; sf.write(C / "section" / f"{g}.wav", x, SR, subtype="FLOAT")
    todo = [f for f in fma()[::2][:30] if not (C / "fma_encodec48" / f"{f.stem}.wav").exists()]
    for k in range(0, len(todo), 6):
        xs = [M.normalise(W.to_analysis_rate(*W.load(f)[:2]).astype(np.float32)) for f in todo[k:k + 6]]
        for f, y in zip(todo[k:k + 6], B.roundtrip("encodec", xs)): sf.write(C / "fma_encodec48" / f"{f.stem}.wav", y, SR, subtype="FLOAT")
    print("codec DONE")


if __name__ == "__main__":
    if "codec" in sys.argv: codec(); sys.exit()
    t = time.time(); F = M.DATA / "final"; clips = lambda c: [F / c / f"{i}.wav" for i in range(2, 241, 4)]; V = M.DATA / "stage_b/voice"; D = M.DATA / "final_demucs"; J = []
    add = lambda n, truth, how, ps: J.extend((n, truth, how, p) for p in ps if isinstance(p, (str, tuple)) or p.exists())
    add("FMA songs", "human", "file", fma()); add("FMA songs + random chord (used for tuning)", "human", "chord", fma()); add("Other FMA songs + new random chord", "human", "chord", fma("train")[:120]); add("MUSDB mixes", "human", "mix", M.songs()); add("MUSDB mixes (stereo WAV)", "human", "stereo_mix", M.songs())
    add("MUSDB vocals", "human", "file", [V / g / "vocals.wav" for g in M.songs()])
    for n, c in (("Dry guitar", "di"), ("Emissary, crunch", "conv_crunch"), ("NAM copy, crunch", "nam_crunch"), ("NAM copy, high gain", "nam_high")): add(n, "human", "file", clips(c))
    add("FMA through EnCodec 48k", "encodec_family", "file", sorted((C / "fma_encodec48").glob("*.wav"))); add("Guitar through EnCodec 48k", "encodec_family", "file", clips("codec_encodec")); add("FMA through EnCodec 24k", "encodec_family", "file", sorted((M.DATA / "stage_a_vocoders/encodec_24k").glob("*.wav")))
    add("HTDemucs vocals", "upsampler_44k1", "file", [D / g / "sep_vocals.wav" for g in M.songs()]); add("HTDemucs backing", "upsampler_44k1", "file", [D / g / "sep_novocals.wav" for g in M.songs()]); add("Vocals through BigVGAN 44k", "upsampler_44k1", "file", [V / g / "bigvgan.wav" for g in M.songs()])
    for n, truth, a in (("The same mixes, original vocal", "human", ("voice", "true", 1)), ("Vocals through Seed-VC", "upsampler_44k1", ("voice", "seedvc", 0)), ("Seed-VC vocal in a mix", "upsampler_44k1", ("voice", "seedvc", 1)), ("BigVGAN vocal in a mix", "upsampler_44k1", ("voice", "bigvgan", 1)), ("RoFormer vocals", "no known comb", ("sep", "roformer", "vocals")), ("RoFormer backing", "no known comb", ("sep", "roformer", "novocals"))): add(n, truth, "stage_b", [(a[0], g, *a[1:]) for g in M.songs()])
    G, K = M.DATA / "stage_d/modern_gen", M.DATA / "stage_d/suno_check"; mp3 = lambda d, q="*": sorted(d.glob(q + ".mp3"))
    add("MUSDB mixes as 48 kHz MP3", "human", "mp3_48k", M.songs("musdb") + M.songs("musdb_train")); add("Suno v4.5-v5.5 (used for choosing the rule)", "suno_family", "file", mp3(G, "suno_*/*")); add("Suno v3 and v3.5, not seen before", "suno_family", "file", mp3(K / "old", "v3*")); add("Suno v4, not seen before", "suno_family", "file", mp3(K / "old", "v4*")); add("Suno v4.5-v5.5, not seen before", "suno_family", "file", mp3(K / "fresh"))
    add("Udio songs", "upsampler_48k", "file", mp3(G / "udio_modern")); add("ACE-Step songs", "upsampler_44k1", "file", sorted((G / "acestep_wav").glob("*.wav")))
    items = M.ROOT / "results/whyflagged_validation_items.csv"; kept = pd.read_csv(items) if "add" in sys.argv else pd.DataFrame(); J = [j for j in J if not len(kept) or j[0] not in set(kept.audio)]
    old = set(M.songs()[:16]); S = [("section", "", "section", p) for p in sorted((C / "section").glob("*.wav")) if p.stem not in old] + [("whole", "", "whole", g) for g in M.songs("musdb_train")[16:]]      # the rule was chosen on the first 36 test songs
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex: R = list(ex.map(job, J, chunksize=4)); T = [] if len(kept) else list(ex.map(job, S))
    d = pd.concat([kept, pd.DataFrame(R)]); d.to_csv(items, index=False); rows = []
    for (n, truth), g in d.groupby(["audio", "truth"], sort=False):
        k = {l: (g.label == l).mean() for l in ("none", "hardware", "unidentified", *W.LABELS.values(), "stretch", "not testable")}; dec = sum(k[l] for l in W.LABELS.values())
        rows.append(dict(audio=n, truth=truth, n=len(g), called_a_decoder=dec, named_right=k.get(truth, np.nan), **k))
    r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results/whyflagged_validation.csv", index=False); print(r.to_string(index=False, float_format="%.3f"))
    if not T: sys.exit()
    q = pd.DataFrame(T); q.to_csv(M.ROOT / "results/whyflagged_sections.csv", index=False); a, h = q[q.coded], q[~q.coded]
    print(f"30 s coded sections found: {a.found.sum()} of {len(a)}, median error at the start {(a.start_s - 45).abs().median():.0f} s, at the end {(a.end_s - 75).abs().median():.0f} s; human songs with a section reported: {(h.extra > 0).sum()} of {len(h)}")
    print(f"{time.time() - t:.0f}s")
