"""How loud must a held synth chord be before detectors flag a human song? Follow-up to the `dsp` set, added after its result was seen.

Another random chord (root, type, waveform, tuning) for each of the 49 MUSDB test songs, held for the whole 120 s at three levels below the mix. Writes results/stage_b/check_held_notes.csv
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soxr
import material as M, detectors as D, cepstral as C, stage_b_score as S
from check_whyflagged import random_chord


def job(a):
    song, lu = a; x = M.backing(song); name = ""
    if lu is not None: y, name = random_chord(len(x), zlib.crc32(("held" + song).encode())); x = M.normalise(x + y * 10 ** (lu / 20))
    f = D.fingerprint(x, *D.BANDS["fourier_codec"])[0]; m = D.to_sonics_format(x)[0]
    return dict(song=song, chord=name, level="untouched" if lu is None else f"{lu} LU", cepstral_codec=C.cepstral_score_fp("cepstral_codec", f)[0], fourier_codec=D.fourier_score("fourier_codec", f), fourier_sonics=D.fourier_score("fourier_sonics", D.fingerprint(m, *D.BANDS["fourier_sonics"])[0]), lofcz=S.lofcz(soxr.resample(x, M.SR, 16000, quality="VHQ")))


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 3))) as ex: d = pd.DataFrame(ex.map(job, [(g, lu) for g in M.songs() for lu in (None, -9, -15, -21)], chunksize=2))
    d.to_csv(M.ROOT / "results/stage_b/check_held_notes.csv", index=False); print(d.groupby("level", sort=False)[["cepstral_codec", "fourier_codec", "fourier_sonics", "lofcz"]].agg(lambda s: (s > .5).mean()).round(3).to_string())
