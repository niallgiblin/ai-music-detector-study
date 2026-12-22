"""Fourier plots for flagged tracks: what the Suno/Udio-fitted detector sees in NAM mixes it flags, next to real AI and human songs."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import material as M, detectors as D, analyse as A, figures as G
AI = "#8a5cd6"
c, m = A.load("controls"), A.load("mixes"); fc, fm = (np.load(M.DATA / "fp" / f"{n}.npz")["fourier_sonics"] for n in ("controls", "mixes"))
fx = D.fingerprint(np.random.default_rng(0).normal(size=16000 * 2).astype(np.float32), *D.BANDS["fourier_sonics"])[1] / 1000
nam = m.cond.str.startswith(("nam_", "rig_")) & (m.level == 0); hit = nam & (m.fourier_sonics > .5); miss = nam & (m.fourier_sonics <= .5)
W = np.load(M.ROOT / "results" / "models" / "fourier_sonics.npz"); print({k: W[k].shape for k in W.files}); print("NAM mixes flagged", int(hit.sum()), "of", int(nam.sum()))
rows = [("Suno/Udio songs (150)", fc[(c.set == "ai_sonics").values], AI), (f"NAM mixes it flags ({int(hit.sum())})", fm[hit.values], G.ORANGE), (f"NAM mixes it passes ({int(miss.sum())})", fm[miss.values], G.ORANGE), ("Human songs, FMA (120)", fc[(c.set == "human_fma").values], G.INK2)]
fig, axs = plt.subplots(len(rows), 1, figsize=(9, 7.2), sharex=True, sharey=True)
for ax, (t, x, col) in zip(axs, rows):
    ax.plot(fx, x.mean(0), color=col, lw=.9); ax.set_title(t); ax.tick_params(length=0); ax.yaxis.grid(True, color=G.GRID, lw=.8)
axs[-1].set_xlabel("frequency, kHz"); fig.supylabel("mean fingerprint (0-1)", fontsize=10, color=G.INK2); fig.tight_layout(); fig.savefig(G.F / "fingerprints_flagged.png"); plt.close(fig)
mu = {t: x.mean(0) for t, x, _ in rows}; a = [*mu.values()]; print("correlation with the AI mean fingerprint: flagged %.2f, passed %.2f, human %.2f" % tuple(np.corrcoef(a[0], a[i])[0, 1] for i in (1, 2, 3)))
