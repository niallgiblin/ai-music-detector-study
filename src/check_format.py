"""Is the 'perfect' Suno/Udio Fourier detector reading AI, or the MP3 format SONICS ships in?
Take the detector fitted WITHOUT format matching and show it human songs before and after a 16 kHz, ~35 kbps MP3 round trip."""
import numpy as np, pandas as pd
import material as M, detectors as D
rows = []
for which in ("controls", "controls30"):
    s, f = pd.read_csv(M.ROOT / "results" / f"scores_{which}.csv"), np.load(M.DATA / "fp" / f"{which}.npz")
    for g, i in s.groupby("set").groups.items():
        for fitted in ("fourier_sonics_nomp3", "fourier_sonics"):
            a = np.array([D.fourier_score(fitted, x) for x in f["fourier_sonics_nomp3"][i]]) > .5
            b = np.array([D.fourier_score(fitted, x) for x in f["fourier_sonics"][i]]) > .5
            rows.append(dict(length=which.replace("controls", "") or "120", fitted_with="format matched" if fitted == "fourier_sonics" else "format NOT matched", songs=g, n=len(i), flagged_original=a.mean(), flagged_after_mp3=b.mean()))
r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results" / "check_format.csv", index=False); print(r.to_string(index=False, float_format="%.3f"))
