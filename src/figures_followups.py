"""Follow-up figures: B (padding vs looping) and A (HTDemucs peaks against NAM)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import material as M, detectors as D, figures as G
from statsmodels.stats.proportion import proportion_confint as ci
d = pd.read_csv(M.ROOT / "results/night_length.csv"); d = d[d.group == "human"]; n = d.item.nunique()
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for ax, det in zip(axs, ("spec_a120", "spec_g120")):
    for kind, col, lab in (("pad", G.ORANGE, "rest filled with silence"), ("loop", G.BLUE, "looped to fill 120 s")):
        xs = [15, 30, 60, 90, 110, 120]; k = np.array([(d[d.variant == ("full" if x == 120 else f"{kind}_{x}")][det] > .5).sum() for x in xs]); lo, hi = ci(k, n, method="wilson")
        ax.fill_between(xs, 100 * lo, 100 * hi, color=col, alpha=.15, lw=0); ax.plot(xs, 100 * k / n, "-o", color=col, lw=2, ms=5, label=lab)
    ax.set(title=G.DET[det], xlabel="seconds of real music in the 120 s window", ylim=(-3, 103)); ax.set_xticks([15, 30, 60, 90, 120]); ax.tick_params(length=0); ax.yaxis.grid(True, color=G.GRID, lw=.8); ax.set_axisbelow(True)
axs[0].set_ylabel("human songs flagged as AI, %"); axs[1].legend(frameon=False, loc="upper right")
fig.suptitle(f"Silence, not content, gets short human songs flagged ({n} songs, 95% band)", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.03); fig.tight_layout(); fig.savefig(G.F / "length.png"); plt.close(fig)

fx = D.fingerprint(np.random.default_rng(0).normal(size=M.SR * 2).astype(np.float32), *D.BANDS["fourier_codec"])[1] / 1000
s, f = pd.read_csv(M.ROOT / "results/scores_demucs.csv"), np.load(M.DATA / "fp/demucs.npz")["fourier_codec"]; p, q = (s[s.cond == c].reset_index().set_index("item")["index"] for c in ("sep_vocals", "true_vocals")); it = p.index.intersection(q.index)
c, h = pd.read_csv(M.ROOT / "results/scores_clips.csv"), np.load(M.DATA / "fp/clips.npz")["fourier_codec"]; g = lambda x: h[c[c.cond == x].sort_values("item").index]
rows = [("EnCodec minus clean guitar", g("codec_encodec") - g("conv_crunch"), G.AQUA), ("HTDemucs vocals minus true vocals", f[p[it]] - f[q[it]], G.INK2), ("NAM minus the amp it copies (crunch)", g("nam_crunch") - g("conv_crunch"), G.ORANGE)]
fig, axs = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True, sharey=True)
for ax, (t, x, col) in zip(axs, rows): ax.plot(fx, x.mean(0), color=col, lw=.9); ax.set_title(t); ax.tick_params(length=0); ax.yaxis.grid(True, color=G.GRID, lw=.8)
axs[-1].set_xlabel("frequency, kHz"); fig.supylabel("change in mean fingerprint", fontsize=10, color=G.INK2); fig.tight_layout(); fig.savefig(G.F / "peaks_added.png"); plt.close(fig)

r = pd.read_csv(M.ROOT / "results/extension_rates.csv"); r = r[r.part.str.startswith("pooled") & (r.gain == 0) & (r.threshold == "0.5")].copy(); r["lo"], r["hi"] = ci((r.rate * r.n).round(), r.n, method="wilson")
n_songs = int(r.n.iloc[0])
conds = [c for c in M.CONDS if c in set(r.cond)]; fig, axs = plt.subplots(1, 4, figsize=(13.6, 4.1), sharey=True)
for ax, det in zip(axs, ("spec_a120", "spec_g120", "fourier_codec", "fourier_sonics")):
    k = r[r.detector == det].set_index("cond")
    for y, c in enumerate(conds): ax.plot([100 * k.lo[c], 100 * k.hi[c]], [y, y], color=G.color(c), lw=2, solid_capstyle="round"); ax.plot(100 * k.rate[c], y, "o", ms=6.5, color=G.color(c), mew=0)
    ax.set(title=G.DET[det], xlim=(-3, 103), xlabel="flagged as AI, %"); ax.set_yticks(range(len(conds)), [G.LABEL[c] for c in conds]); ax.tick_params(length=0); ax.xaxis.grid(True, color=G.GRID, lw=.8); ax.set_axisbelow(True)
axs[0].invert_yaxis(); fig.suptitle(f"Human mixes containing the guitar, flagged as AI ({n_songs} full-length songs, guitar as loud as the backing)", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.02); G.legend(fig); fig.savefig(G.F / "flag_rates_mixes_146.png"); plt.close(fig)
