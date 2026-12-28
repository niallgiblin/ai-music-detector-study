"""Stage E figure: which parts of the 28 falsely flagged songs pushed the score up. From results/stage_e/*_effects.csv and results/stage_e_stems.csv."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from figures import BLUE, ORANGE, INK2, GRID, R, F
from explain import EDGES

NAMES = {"spec_g120": "SpecTTTra gamma 120 s", "spec_a120": "SpecTTTra alpha 120 s", "spec_a5_mean": "SpecTTTra alpha 5 s", "fourier_sonics": "Fourier, Suno/Udio-fitted", "ast60": "AST 60 s"}
pole = LinearSegmentedColormap.from_list("pole", [BLUE, "#efefef", ORANGE]); pole.set_bad("white")
khz = lambda v: f"{v / 1000:g}"


def parts():
    e = pd.concat([pd.read_csv(R / f"stage_e/{d}_{a}_effects.csv", dtype={"item": str}) for d in NAMES for a in ("bands", "time")]); s = pd.read_csv(R / "stage_e_stems.csv"); s["k"] = s.part.map({"drums": 0, "bass": 1, "vocals": 2})
    rows, ys, y = [], [], 0
    for d in NAMES:
        for i in e[e.detector == d].drop_duplicates("item").sort_values("p", ascending=False)["item"]: rows.append((d, i)); ys.append(y); y += 1
        y += 1.15
    top = y - 1.15; fig, axs = plt.subplots(1, 3, figsize=(10.6, 9), sharey=True, gridspec_kw=dict(width_ratios=[7, 12, 3], wspace=.07))
    for ax, q, n, title in ((axs[0], e[e.axis == "bands"], 7, "Frequency"), (axs[1], e[e.axis == "time"], 12, "Time"), (axs[2], s, 3, "Stem")):
        m = q.pivot_table(index=["detector", "item"], columns="k", values="effect")
        for r, yy in zip(rows, ys):
            if r in m.index: v = m.loc[r].values; im = ax.pcolormesh(np.arange(n + 1), [yy, yy + 1], (v / np.abs(v).max())[None], cmap=pole, vmin=-1, vmax=1, edgecolor="white", lw=1.5)
            else: ax.text(n / 2, yy + .5, "no stems", ha="center", va="center", fontsize=8, color=INK2)
        ax.set_title(title); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
    axs[0].set_ylim(top, -.9); axs[0].set_yticks([v + .5 for v in ys], [i if not i.isdigit() else f"FMA {i}" for _, i in rows], fontsize=8.5)
    for d in NAMES: axs[0].text(0, ys[[r[0] for r in rows].index(d)] - .15, NAMES[d], fontsize=8.5, color=INK2, va="bottom")
    axs[0].set_xticks(range(8), [khz(v) for v in EDGES], fontsize=8.5); axs[0].set_xlabel("kHz"); axs[1].set_xticks([0, 6, 12], ["start", "middle", "end"], fontsize=8.5); axs[1].set_xlabel("12 equal windows"); axs[1].get_xticklabels()[0].set_ha("left"); axs[1].get_xticklabels()[2].set_ha("right"); axs[2].set_xticks([.5, 1.5, 2.5], ["drums", "bass", "vocals"], fontsize=8.5, rotation=45, ha="right")
    c = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=.018, pad=.085, aspect=45); c.set_ticks([-1, 0, 1], labels=["pulls towards human", "no effect", "pulls towards AI (strongest part of the song)"]); c.outline.set_visible(False); c.ax.tick_params(length=0, labelsize=8.5)
    fig.suptitle("What pushed 28 false flags up: often a frequency range or a stem, rarely one moment", x=-.12, ha="left", fontsize=12.5, fontweight="bold", y=.94); fig.savefig(F / "stage_e_parts.png"); plt.close(fig)


if __name__ == "__main__": parts()
