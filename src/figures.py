"""README figures. Colours: validated three-slot palette, one colour per kind of processing in every figure."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import material as M, detectors as D, analyse as A

R, F = M.ROOT / "results", M.ROOT / "figures"
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 170, "savefig.bbox": "tight"})
KIND = {"conv": (BLUE, "Conventional amp sim"), "nam": (ORANGE, "Neural capture (NAM)"), "codec": (AQUA, "Neural codec (known positive)")}
LABEL = {"di": "Dry DI", "conv_clean": "Emissary clean", "conv_crunch": "Emissary crunch", "conv_high": "Emissary high gain", "nam_clean": "NAM of Emissary clean", "nam_crunch": "NAM of Emissary crunch", "nam_high": "NAM of Emissary high gain",
         "rig_clean": "NAM Twin Reverb", "rig_crunch": "NAM Hiwatt DR103", "rig_high": "NAM Orange TH30", "codec_encodec": "Crunch through EnCodec"}
DET = {"spec_a120": "SpecTTTra alpha 120 s", "spec_g120": "SpecTTTra gamma 120 s", "spec_a5_mean": "SpecTTTra alpha 5 s", "spec_g5_mean": "SpecTTTra gamma 5 s", "fourier_codec": "Fourier, codec-fitted", "fourier_sonics": "Fourier, Suno/Udio-fitted"}
color = lambda c: INK2 if c == "di" else KIND["nam" if c.startswith("rig") else c.split("_")[0]][0]


def legend(fig, y=-0.02):
    h = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c, label=l) for c, l in KIND.values()]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, y))


def rates(level, dets, name, title, gain=0):
    r = pd.read_csv(R / "summary_rates.csv"); r = r[(r.level == level) & (r.gain == gain) & (r.threshold == "0.5")]
    conds = [c for c in M.CONDS if c in set(r.cond)]
    fig, axs = plt.subplots(1, len(dets), figsize=(3.0 * len(dets) + 1.6, 4.3), sharey=True)
    for ax, d in zip(axs, dets):
        g = r[r.detector == d].set_index("cond")
        for y, c in enumerate(conds):
            ax.plot([100 * g.lo[c], 100 * g.hi[c]], [y, y], color=color(c), lw=2, solid_capstyle="round"); ax.plot(100 * g.rate[c], y, "o", ms=6.5, color=color(c), mew=0)
        ax.set(title=DET[d], xlim=(-3, 103), xlabel="flagged as AI, %"); ax.set_yticks(range(len(conds)), [LABEL[c] for c in conds]); ax.tick_params(length=0); ax.xaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    axs[0].invert_yaxis(); fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.02); legend(fig); fig.savefig(F / f"{name}.png"); plt.close(fig)


def spectra(name="fingerprints"):
    """Mean 5-16 kHz fingerprint over all clips. Dry DI already carries 60 Hz odd-harmonic hum (120 Hz comb) + 2 kHz USB lines; the codec adds tall deconvolution spikes."""
    s, f = pd.read_csv(R / "scores_clips.csv"), np.load(M.DATA / "fp" / "clips.npz")["fourier_codec"]
    fx = D.fingerprint(np.random.default_rng(0).normal(size=M.SR * 2).astype(np.float32), *D.BANDS["fourier_codec"])[1] / 1000
    show = ["di", "conv_crunch", "nam_crunch", "rig_crunch", "codec_encodec"]
    titles = dict(LABEL, di="Dry DI (60 Hz pickup hum comb + 8/10 kHz USB clock lines in source recordings)")
    fig, axs = plt.subplots(len(show), 1, figsize=(9, 8.6), sharex=True, sharey=True)
    for ax, c in zip(axs, show):
        ax.plot(fx, f[(s.cond == c).values].mean(0), color=color(c), lw=.9); ax.set_title(titles[c]); ax.tick_params(length=0); ax.yaxis.grid(True, color=GRID, lw=.8)
    axs[-1].set_xlabel("frequency, kHz"); fig.supylabel("mean fingerprint (0-1)", fontsize=10, color=INK2); fig.tight_layout(); fig.savefig(F / f"{name}.png"); plt.close(fig)


def shifts(level, dets, name, title, gain=0):
    """Paired change in score, NAM twin minus its own conventional original."""
    d = A.load(level); d = d[d.level == gain] if "level" in d else d
    fig, axs = plt.subplots(1, len(dets), figsize=(3.0 * len(dets) + 1, 3.0), sharey=True); rng = np.random.default_rng(0)
    for ax, det in zip(axs, dets):
        w = d.pivot(index="item", columns="cond", values=det); ax.axvline(0, color=INK2, lw=1)
        for y, t in enumerate(M.TONES):
            x = (A.logit(w[f"nam_{t}"]) - A.logit(w[f"conv_{t}"])).dropna(); ax.plot(x, y + rng.uniform(-.22, .22, len(x)), "o", ms=3, color=ORANGE, alpha=.35, mew=0); ax.plot([x.median()] * 2, [y - .32, y + .32], color=INK, lw=2)
        ax.set(title=DET[det], xlabel="score change (logit)"); ax.set_yticks(range(3), ["clean", "crunch", "high gain"]); ax.tick_params(length=0); ax.xaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
        m = max(abs(np.array(ax.get_xlim()))); ax.set_xlim(-m, m)
    axs[0].invert_yaxis(); fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.04); fig.tight_layout(); fig.savefig(F / f"{name}.png"); plt.close(fig)


if __name__ == "__main__":
    rates("clips", ["spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics"], "flag_rates_clips", "Solo guitar clips flagged as AI (240 clips per row, 95% interval)")
    rates("medleys", ["spec_a120", "spec_g120", "fourier_codec", "fourier_sonics"], "flag_rates_medleys", "120 s guitar medleys flagged as AI (95% interval)")
    rates("mixes", ["spec_a120", "spec_g120", "fourier_codec", "fourier_sonics"], "flag_rates_mixes", "Human mixes containing the guitar, flagged as AI (guitar as loud as the backing)")
    shifts("clips", ["spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics"], "paired_shift", "Does the neural capture score more 'AI' than the amp it copies? (right = more AI)")
    spectra()
