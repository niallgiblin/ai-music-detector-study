"""Stage A figures: evasion, attribution and localisation, vocoders. Reads results/ only."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import material as M, figures as G

R, F = M.ROOT / "results", M.ROOT / "figures"
PURPLE, NEUTRAL = "#8a5cd6", "#dfe3e6"


def dots(ax, ys, series, xlim, xlabel):
    """One row per case, one marker per series. Rows are categories, so nothing is joined up."""
    for y in ys: ax.axhline(y, color=G.GRID, lw=.8, zorder=0)
    off = np.linspace(-.17, .17, len(series)) if len(series) > 1 else [0]      # small steps, so equal values do not hide each other
    for (vals, col, mk, lab), o in zip(series, off): ax.plot(vals, ys + o, mk, ms=8, color=col, mec="white", mew=1.2, label=lab, ls="", zorder=3)
    ax.set(xlim=xlim, xlabel=xlabel); ax.set_ylim(max(ys) + .6, min(ys) - .6); ax.tick_params(length=0)


def evasion():
    d = pd.read_csv(R / "stage_a_evasion.csv")
    order = {"clean": "Untouched", "opus_64k": "Opus 64 kbps", "time_stretch_+4pct": "Time-stretch +4%", "varispeed_+1pct": "Speed +1%", "varispeed_+3pct": "Speed +3%", "varispeed_-4pct": "Speed -4%", "pitch_shift_+1st": "Pitch +1 semitone", "wow_flutter": "Tape wow and flutter"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, suite, title, dets in ((axs[0], "SONICS (Suno/Udio, 1-7 kHz)", "Suno and Udio songs (60 AI, 60 human)", [("fourier_sonics", G.ORANGE, "s", "Fixed-bin Fourier"), ("spec_g5_mean", PURPLE, "^", "SpecTTTra gamma 5 s"), ("cepstral_sonics", G.BLUE, "o", "Shift-invariant"), ("viterbi_sonics", G.AQUA, "D", "Drift tracker")]),
                                   (axs[1], "Wideband EnCodec (5-16 kHz)", "Human songs through EnCodec (40, 40)", [("fourier_codec", G.ORANGE, "s", ""), ("cepstral_codec", G.BLUE, "o", ""), ("viterbi_codec", G.AQUA, "D", "")])):
        q = d[d.suite == suite].pivot(index="perturbation", columns="detector", values="ai_recall_at_5pct_fp").loc[list(order)]
        dots(ax, np.arange(len(order)), [(100 * q[k].values, c, m, l) for k, c, m, l in dets], (-4, 104), "AI caught when 5% of human songs are flagged, %"); ax.set_title(title)
    axs[0].set_yticks(range(len(order)), order.values()); fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 0))
    fig.suptitle("A shift-invariant detector survives speed and pitch changes. Tape wobble still beats it; the drift tracker wins back over half", x=.01, ha="left", fontweight="bold", fontsize=11.5)
    fig.tight_layout(); fig.savefig(F / "stage_a_evasion.png"); plt.close(fig)


def attribution():
    old, new = pd.read_csv(R / "stage_a_attribution.csv").set_index("population"), pd.read_csv(R / "stage_a_attribution_v2.csv").set_index("population")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    left = np.zeros(len(new)); y = np.arange(len(new))
    for k, c, l in (("none", NEUTRAL, "No comb"), ("hardware", G.BLUE, "Mains hum or clock"), ("unidentified", G.AQUA, "Unidentified (often a held note)"), ("upsampler_44k1", PURPLE, "44.1 kHz upsampler (HTDemucs)"), ("encodec_family", G.ORANGE, "EnCodec family")):
        a.barh(y, 100 * new[k], left=left, height=.68, color=c, edgecolor="white", lw=1.5, label=l); left += 100 * new[k].values
    a.set_yticks(y, new.index); a.invert_yaxis(); a.axhline(7.5, color=G.INK2, lw=.8); a.set(xlim=(0, 100), xlabel="share of held-out items, %"); a.tick_params(length=0)
    a.set_title("What left the comb? Human audio above the line"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.42, -.13), ncol=3, fontsize=8.5)
    h, c = pd.read_csv(R / "stage_a_hybrid_localization.csv"), pd.read_csv(R / "check_stage_a_ceiling.csv"); h = h[h.detector.str.startswith("cepstral")].set_index(["condition", "gain_lu"]).mean_val
    q = c[c.detector == "cepstral_codec_sw4"].set_index("insert").mean_auc
    rows = [("Whole mix through EnCodec", q["whole mix"]), ("Guitar through EnCodec, no backing", q["bare guitar"]), ("Same guitar in the mix, 0 LU", h["hybrid_encodec", 0]), ("Same guitar in the mix, -6 LU", h["hybrid_encodec", -6]), ("MusicGen guitar in the mix, 0 LU", h["hybrid_musicgen", 0]), ("MusicGen guitar in the mix, -6 LU", h["hybrid_musicgen", -6])]
    dots(b, np.arange(len(rows)), [([v for _, v in rows], G.BLUE, "o", "")], (.42, 1.04), "AUC for finding the 20-30 s insert (0.5 = chance)"); b.axvline(.5, color=G.INK2, ls="--", lw=1)
    for i, (_, v) in enumerate(rows): b.text(v + (-.018 if v > .95 or v < .5 else .018), i - .27, f"{v:.2f}", ha="right" if v > .95 or v < .5 else "left", va="center", fontsize=8.5, color=G.INK2)
    b.set_yticks(range(len(rows)), [r for r, _ in rows]); b.set_title("4 s windows find a coded section, not a coded stem")
    fig.tight_layout(); fig.savefig(F / "stage_a_attribution_hybrid.png"); plt.close(fig)


def vocoders():
    d, sp, chk = pd.read_csv(R / "stage_a_vocoders.csv").set_index("condition"), np.load(R / "stage_a_vocoder_spectra.npz"), pd.read_csv(R / "check_stage_a_codecs.csv")
    fig = plt.figure(figsize=(13, 5)); g = fig.add_gridspec(3, 2, width_ratios=[1.1, 1], hspace=.55, wspace=.42)
    for i, (k, t, c) in enumerate((("human_24k", "Human songs", G.INK2), ("encodec_24k", "EnCodec 24 kHz, transposed convolutions", G.ORANGE), ("vocos_encodec_24k", "Vocos on the same EnCodec tokens, no transposed convolution", G.BLUE))):
        ax = fig.add_subplot(g[i, 0]); ax.plot(sp["freqs"] / 1000, sp[k], color=c, lw=.8); ax.set_title(t, fontsize=9.5); ax.set(ylim=(0, .9), xlim=(4, 11.4)); ax.tick_params(length=0); ax.yaxis.grid(True, color=G.GRID, lw=.8)
        if i < 2: ax.set_xticklabels([])
        else: ax.set_xlabel("frequency, kHz")
        if i == 1: ax.set_ylabel("mean residual spectrum")
    ax = fig.add_subplot(g[:, 1]); neural = {"encodec_24k": "EnCodec 24 kHz", "vocos_encodec_24k": "Vocos, EnCodec tokens", "vocos_mel_24k": "Vocos, mel input"}; y = np.arange(3)
    f = chk.pivot(index="fitted_on", columns="features", values="auc").loc[list(neural)]
    dots(ax, y, [(d.loc[list(neural)].zeroshot_comb_auc.values, G.ORANGE, "s", "Comb strength, nothing fitted"), (f.magnitude.values, PURPLE, "^", "Fitted on the magnitude residual"), (f.phase.values, G.AQUA, "D", "Fitted on phase and modulation")], (.45, 1.03), "AUC against the same human songs (0.5 = chance)")
    ax.axvline(.5, color=G.INK2, ls="--", lw=1); ax.set_yticks(y, neural.values()); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=1, fontsize=9); ax.set_title("Weaker comb, same giveaway once a detector is fitted")
    fig.suptitle("Dropping transposed convolutions changes the fingerprint. It does not remove it", x=.01, ha="left", fontweight="bold", fontsize=11.5)
    fig.savefig(F / "stage_a_vocoders.png"); plt.close(fig)


if __name__ == "__main__":
    evasion(); attribution(); vocoders(); print("stage A figures saved")
