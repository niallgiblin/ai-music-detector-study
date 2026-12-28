"""Figures for the Splice Variation pairs, from results/splice_tests.csv and results/splice_check_pattern.csv."""
import pathlib, sys
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from figures import BLUE, ORANGE, INK, INK2, GRID, R, F

NAMES = {"spec_a5_mean": "SpecTTTra alpha 5 s", "spec_g5_mean": "SpecTTTra gamma 5 s", "spec_a120": "SpecTTTra alpha 120 s", "spec_g120": "SpecTTTra gamma 120 s", "fourier_codec": "Fourier, codec-fitted",
         "fourier_sonics": "Fourier, Suno/Udio-fitted", "cepstral_codec": "Shift-invariant, codec-fitted", "lofcz": "lofcz", "ast60": "AST 60 s", "wf_decoder_comb": "WhyFlagged names a decoder"}


def flags():
    t = pd.read_csv(R / "splice_tests.csv"); t = t[t.analysis == "main"]
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
    for ax, (ctx, title) in zip(axs, (("solo", "Loop on its own"), ("in_mix_-6LU", "Same loop in a human mix, 6 LU below it"))):
        g = t[t.context == ctx].set_index("detector")
        for y, k in enumerate(NAMES):
            a, b = 100 * g.ctrl_rate[k], 100 * g.test_rate[k]
            ax.plot([a, b], [y, y], color=GRID, lw=3, zorder=1); ax.plot(a, y, "o", ms=11, mfc="white", mec=BLUE, mew=2, zorder=2); ax.plot(b, y, "o", ms=6, color=ORANGE, mew=0, zorder=3)
            ax.text(max(a, b) + 1.6, y, f"{a:.0f} to {b:.0f}%", va="center", fontsize=9, color=INK2)
        ax.set(title=title, xlim=(-1.5, 34), xlabel="flagged as AI, % of 86 loops"); ax.set_yticks(range(len(NAMES)), NAMES.values()); ax.tick_params(length=0); ax.xaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    axs[0].invert_yaxis()
    h = [plt.Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec=BLUE, mew=2, label="Original loop"), plt.Line2D([], [], marker="o", ls="", ms=6.5, color=ORANGE, label="Its Splice Variation")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 0)); fig.suptitle("No detector flags Splice Variations significantly more than their originals", x=.01, ha="left", fontsize=12.5, fontweight="bold", y=1.0)
    fig.tight_layout(); fig.savefig(F / "splice_flags.png"); plt.close(fig)


def pattern():
    p = pd.read_csv(R / "splice_check_pattern.csv"); fig, axs = plt.subplots(2, 1, figsize=(10.2, 4.2), sharex=True, sharey=True)
    for ax, col, c, title in ((axs[0], "original_db", BLUE, "86 originals, averaged: no shared lines"), (axs[1], "variation_db", ORANGE, "86 Splice Variations, averaged: weak lines at the same, uneven frequencies")):
        ax.plot(p.hz / 1000, p[col], color=c, lw=.8); ax.set(title=title, ylabel="dB", xlim=(5, 16), ylim=(-.25, .42)); ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    axs[1].set_xlabel("frequency, kHz"); fig.tight_layout(); fig.savefig(F / "splice_pattern.png"); plt.close(fig)


if __name__ == "__main__": flags(); pattern()
