"""Turn raw amp output into finished clips, and run clips / songs through neural codecs.

    python src/build.py final <condition>...     cab, 44.1 kHz, -14 LUFS -> data/final/
    python src/build.py codec_guitar             conv_crunch -> EnCodec (positive control on guitar)
    python src/build.py codec_songs              FMA -> EnCodec fingerprints (fits fourier_codec)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, functools, numpy as np, soundfile as sf, soxr, torch
import material as M, detectors as D

DEV = "mps"


@functools.lru_cache(None)
def _model(name):
    from transformers import EncodecModel, DacModel
    return (EncodecModel.from_pretrained("facebook/encodec_48khz") if name == "encodec" else DacModel.from_pretrained("descript/dac_44khz")).to(DEV).eval()


def roundtrip(name, xs):
    """Encode and decode a list of mono 44.1 kHz clips at the codec's top bitrate. Work is batched across clips."""
    m = _model(name); sr, seg, bs = (48000, 480000, 8) if name == "encodec" else (M.SR, 2 * M.SR, 1)
    ys = [soxr.resample(x, M.SR, sr, quality="VHQ") if sr != M.SR else x for x in xs]
    where = [(k, i) for k, y in enumerate(ys) for i in range(0, len(y), seg)]
    out = [np.zeros(len(y), np.float32) for y in ys]
    with torch.no_grad():
        for b in range(0, len(where), bs):
            part = where[b:b + bs]
            x = torch.from_numpy(np.stack([np.pad(ys[k][i:i + seg], (0, seg - len(ys[k][i:i + seg]))) for k, i in part])).to(DEV)[:, None]
            if name == "encodec":
                r = m(x.repeat(1, 2, 1), torch.ones(len(part), 1, seg, device=DEV, dtype=torch.bool), bandwidth=24.0).audio_values.mean(1)
            else:
                r = m(x).audio_values.reshape(len(part), -1)
            for (k, i), y in zip(part, r.cpu().numpy()):
                n = min(seg, len(out[k]) - i, len(y)); out[k][i:i + n] = y[:n]
    return [soxr.resample(y, sr, M.SR, quality="VHQ") if sr != M.SR else y for y in out]


def final(conds):
    for c in conds:
        out = M.DATA / "final" / c; out.mkdir(parents=True, exist_ok=True)
        ids = sorted(int(p.stem) for p in (M.DATA / "egdb_di").glob("*.wav"))
        for i in ids:
            sf.write(out / f"{i}.wav", M.finish(c, i), M.SR, subtype="FLOAT")
        print(f"final {c}: {len(ids)}", flush=True)


def codec_guitar(name="encodec", overwrite=False):
    out = M.DATA / "final" / f"codec_{name}"; out.mkdir(parents=True, exist_ok=True)
    ids = [i for i in sorted(int(p.stem) for p in (M.DATA / "final" / "conv_crunch").glob("*.wav")) if overwrite or not (out / f"{i}.wav").exists()]
    for k in range(0, len(ids), 8):
        for i, y in zip(ids[k:k + 8], roundtrip(name, [M.clip("conv_crunch", i) for i in ids[k:k + 8]])):
            sf.write(out / f"{i}.wav", M.normalise(y), M.SR, subtype="FLOAT")
        if k % 80 == 0: print(f"codec_{name} {k + 8}/{len(ids)}", flush=True)
    print(f"codec_{name} DONE", flush=True)


def codec_songs(name="encodec"):
    """Fingerprints of 30 s song excerpts, original and through the codec."""
    import score
    files = [(s, f) for s in ("train", "test") for f in sorted((M.DATA / "fma" / s).glob("*.mp3"))]; X, meta = [], []
    for k in range(0, len(files), 6):
        batch = []
        for s, f in files[k:k + 6]:
            try: batch.append((s, f.stem, score.load_song(str(f), 30)[0]))
            except Exception as e: print("SKIP", f.name, e, flush=True)
        for (s, stem, x), y in zip(batch, roundtrip(name, [b[2] for b in batch])):
            for kind, z in (("real", x), (name, M.normalise(y))):
                X.append(D.fingerprint(z, *D.BANDS["fourier_codec"])[0]); meta.append((s, stem, kind))
        if k % 60 == 0: print(f"codec_songs {k + 6}/{len(files)}", flush=True)
    np.savez(M.DATA / "fp" / "codec_songs.npz", X=np.stack(X), meta=np.array(meta))
    print("codec_songs DONE", len(X), flush=True)


if __name__ == "__main__":
    {"final": lambda: final(sys.argv[2:]), "codec_guitar": lambda: codec_guitar(overwrite="--overwrite" in sys.argv), "codec_songs": codec_songs}[sys.argv[1]]()
