"""Follow-up A: does neural stem separation make human music look like AI?

HTDemucs upsamples with transposed convolutions, the layer the Fourier account blames; NAM does not.
Each separated stem is compared with the true human stem of the same MUSDB18-HQ test song (held out from HTDemucs training).
Writes data/final_demucs/<song>/<cond>.wav; score with: python src/score.py demucs
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, soundfile as sf, torch
import material as M


def stereo(song, s):
    raw = (M.DATA / "musdb" / song / f"{s}.wav").read_bytes(); at = raw.index(b"data") + 8
    x = np.frombuffer(raw[at: at + (len(raw) - at) // 4 * 4], "<i2").reshape(-1, 2)[20 * M.SR: 140 * M.SR] / 32768
    return np.pad(x, ((0, 120 * M.SR - len(x)), (0, 0))).T.astype(np.float32)


if __name__ == "__main__":
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    m = get_model("htdemucs").eval(); print("sources", m.sources, "rate", m.samplerate, flush=True)
    for k, song in enumerate(M.songs()):
        out = M.DATA / "final_demucs" / song; out.mkdir(parents=True, exist_ok=True)
        if (out / "sep_resum.wav").exists(): continue
        d, b, v = (stereo(song, s) for s in ("drums", "bass", "vocals")); mix = torch.from_numpy(d + b + v)
        ref = mix.mean(0); z = (mix - ref.mean()) / ref.std()
        with torch.no_grad():
            est = apply_model(m, z[None], device="mps", split=True, overlap=0.25, shifts=0)[0] * ref.std() + ref.mean()
        e = dict(zip(m.sources, est.cpu().numpy()))
        clips = dict(true_vocals=v, sep_vocals=e["vocals"], true_novocals=d + b, sep_novocals=e["drums"] + e["bass"] + e["other"],
                     true_mix=d + b + v, sep_resum=sum(e.values()))
        for n, x in clips.items(): sf.write(out / f"{n}.wav", M.normalise(x.mean(0)), M.SR, subtype="FLOAT")
        if k % 10 == 0: print(f"demucs {k + 1}/50", flush=True)
    print("demucs DONE", flush=True)
