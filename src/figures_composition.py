"""Follow-up D: how well AI-written guitar parts separate from human ones, distinctive parts only."""
import pandas as pd, matplotlib.pyplot as plt
import material as M, figures as G
a = pd.read_csv(M.ROOT / "results/composition_summary.csv").query("subset == 'distinctive'").set_index("detector"); b = pd.read_csv(M.ROOT / "results/composition_confirm.csv").query("set == 'new' and subset == 'distinctive'").set_index(["score", "cond"])
conds = (("score", "as written"), ("played", "played (simulated)"), ("transcribed", "played + transcribed (simulated)"), ("basic_pitch", "played + Basic Pitch (audio-to-MIDI)"))
groups = [("Planned score (second run)", G.INK2, [("model that wrote the parts", a.loc["self"]), ("another model", a.loc["other"])]),
          ("Difference between the two models (new pairs)", G.BLUE, [(l, b.loc[("ratio", c)]) for c, l in conds if ("ratio", c) in b.index]),
          ("Another model alone, pitch only (new pairs)", G.ORANGE, [(l, b.loc[("outsider", c)]) for c, l in conds if ("outsider", c) in b.index])]
fig, ax = plt.subplots(figsize=(9.0, 5.0)); y, ticks = 0, []
for title, col, rows in groups:
    ax.text(.262, y, title, fontsize=9.5, fontweight="bold", va="center"); y += 1
    for lab, r in rows: ax.plot([r.lo, r.hi], [y, y], color=col, lw=2, solid_capstyle="round"); ax.plot(r.auc, y, "o", ms=8, color=col, mec="white", mew=1.5); ax.text(1.005, y, f"{r.auc:.2f}", va="center", fontsize=9.5); ticks.append((y, lab)); y += 1
    y += .4
ax.axvline(.5, color=G.INK2, lw=1, ls=(0, (4, 3))); ax.text(.505, y - .55, "chance", fontsize=9, color=G.INK2, va="center")
ax.set(xlim=(.25, 1), ylim=(y - .2, -.7), xlabel="AUC with 95% interval (1 = perfect separation)"); ax.set_yticks(*zip(*ticks)); ax.tick_params(length=0); ax.xaxis.grid(True, color=G.GRID, lw=.8); ax.set_axisbelow(True)
fig.suptitle("AI-written guitar parts barely stand out once played and transcribed", x=0.01, ha="left", fontsize=12.5, fontweight="bold"); fig.tight_layout(); fig.savefig(G.F / "composition.png"); plt.close(fig)
