"""Stage B figures: the tool-by-detector matrix, what each tool adds to the highs, held notes. Reads results/ and data/fp/."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import material as M, detectors as D, figures as G

R, F = M.ROOT / "results", M.ROOT / "figures"; INK, MUTED = "#191919", "#666666"
TOOLS = [("lstm", "lstm_clean", "LSTM amp, clean, solo guitar"), ("lstm", "lstm_crunch", "LSTM amp, crunch, solo guitar"), ("lstm", "lstm_high", "LSTM amp, high gain, solo guitar"), ("lstm_mix", "lstm_crunch", "LSTM amp in a full mix"), ("gset", "lstm", "LSTM amp, solo over comping"), ("gset", "nam", "NAM, solo over comping"),
         ("sep", "htdemucs_vocals", "Vocals from HTDemucs"), ("sep", "roformer_vocals", "Vocals from RoFormer"), ("sep", "htdemucs_novocals", "Backing from HTDemucs"), ("sep", "roformer_novocals", "Backing from RoFormer"),
         ("voice", "bigvgan_vocal", "Vocal through BigVGAN"), ("voice", "seedvc_vocal", "Vocal through Seed-VC"), ("voice", "bigvgan_mix", "BigVGAN vocal in a mix"), ("voice", "seedvc_mix", "Seed-VC vocal in a mix"),
         ("dsp", "sampler_12bit", "12-bit sampler"), ("dsp", "channel_vocoder", "Channel vocoder on the vocal"), ("dsp", "hard_clip", "Hard clipping, 6 dB"), ("dsp", "held_chord", "Held synth chord")]
DETS = [("spec_a5_mean", "SpecTTTra\nalpha 5 s"), ("spec_g5_mean", "SpecTTTra\ngamma 5 s"), ("spec_a120", "SpecTTTra\nalpha 120 s"), ("spec_g120", "SpecTTTra\ngamma 120 s"), ("fourier_sonics", "Fourier,\nSuno/Udio"), ("lofcz", "lofcz"), ("ast60", "AST\n60 s"), ("fourier_codec", "Fourier,\ncodec"), ("cepstral_codec", "Shift-inv.,\ncodec")]


def matrix():
    t = pd.read_csv(R / "stage_b_tests.csv").set_index(["set", "test", "detector"]); rows = [q for q in TOOLS if (t.index.get_level_values(0) == q[0]).any()]
    fig, ax = plt.subplots(figsize=(12, .4 * len(rows) + 1.9)); cm = plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fd", "#9dc8f7", "#338ced", "#1757ac"])
    for i, (s, c, _) in enumerate(rows):
        for j, (k, _) in enumerate(DETS):
            if (s, c, k) not in t.index: ax.text(j, i, "\u2013", ha="center", va="center", color=MUTED); continue
            q = t.loc[(s, c, k)]; sig = q.p_holm < .05 and q["diff"] > 0; col = cm(min(1.0, float(q["diff"]) / .5)) if sig else "#f4f4f4"
            ax.add_patch(plt.Rectangle((j - .48, i - .46), .96, .92, color=col, lw=0)); v = 100 * q["diff"]; dark = sig and q["diff"] > .2
            ax.text(j, i, ("0" if abs(v) < .05 else f"{v:+.0f}" if abs(v) >= 9.95 else f"{v:+.1f}").replace("-", "\u2212") + ("" if q.gate else "*"), ha="center", va="center", color="white" if dark else INK, fontsize=10, fontweight="bold" if sig else "normal")
    ax.set(xlim=(-.5, len(DETS) - .5), ylim=(len(rows) - .5, -.5)); ax.set_xticks(range(len(DETS)), [d for _, d in DETS]); ax.set_yticks(range(len(rows)), [q[2] for q in rows]); ax.xaxis.tick_top(); ax.tick_params(length=0); ax.grid(False)
    for e in ax.spines.values(): e.set_visible(False)
    fig.text(.01, .01, "Change in the share of human items flagged, in points, against the same music without the tool. Blue: significant increase (McNemar, Holm). *: the detector failed the quality gate at this length.", fontsize=9, color=MUTED); fig.suptitle(TITLE["matrix"], x=.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, .03, 1, .98)); fig.savefig(F / "stage_b_matrix.png"); plt.close(fig)


def traces():
    """Average change in the residual, and how often a detector built for the job picks the processed version."""
    _, f = D.fingerprint(np.zeros(2 * M.SR, np.float32), *D.BANDS["fourier_codec"]); show = [("sep", "htdemucs_vocals", "true_vocals", "HTDemucs", 44100 / 512), ("sep", "roformer_vocals", "true_vocals", "Mel-Band RoFormer", None), ("voice", "bigvgan_vocal", "true_vocal", "BigVGAN", 44100 / 512), ("voice", "seedvc_vocal", "true_vocal", "Seed-VC, which renders through BigVGAN", 44100 / 512)]
    fig, axs = plt.subplots(len(show), 1, figsize=(12, 7.6), sharex=True, sharey=True); p = pd.read_csv(R / "stage_b_purpose_built.csv").query("fitted_on == 'same process'").set_index("tested_on")
    for ax, (s, a, b, name, step) in zip(axs, show):
        d = pd.read_csv(R / f"stage_b/{s}_cpu.csv"); X = np.load(M.DATA / "fp" / f"stage_b_{s}.npz")["X"]; y = X[(d.cond == a).values].mean(0) - X[(d.cond == b).values].mean(0); y = y - np.median(y); ax.plot(f / 1000, y, color=G.BLUE, lw=.8)
        if step: ax.plot(np.arange(np.ceil(5000 / step), 16000 // step + 1) * step / 1000, np.full(int(16000 // step - np.ceil(5000 / step)) + 1, 1.0), "|", color=MUTED, ms=5, mew=.7)
        q = p.loc[a]; ax.set_title(f"{name}" + (f": ticks every {step:.1f} Hz" if step else ""), loc="left", fontsize=10.5); ax.text(1, 1.04, f"a detector built for it is right on {100 * q.pairs_right:.0f}% of pairs ({100 * q.lo:.0f}-{100 * q.hi:.0f}%)", transform=ax.transAxes, ha="right", fontsize=10, color=INK)
    axs[0].set(xlim=(5, 16), ylim=(-.2, 1.08)); axs[-1].set_xlabel("Frequency, kHz"); fig.supylabel("Average change in the residual (0-1 scale)", fontsize=10); fig.suptitle(TITLE["traces"], x=.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(.01, 0, 1, .99)); fig.savefig(F / "stage_b_traces.png"); plt.close(fig)


def held():
    d = pd.read_csv(R / "stage_b/check_held_notes.csv"); lv = ["untouched", "-21 LU", "-15 LU", "-9 LU"]; fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, c, m, n, dy in (("cepstral_codec", G.BLUE, "o", "Shift-invariant, codec", 0), ("fourier_sonics", G.ORANGE, "s", "Fourier, Suno/Udio", 0), ("lofcz", G.AQUA, "D", "lofcz and Fourier, codec", -2.2)):
        y = [100 * (d[d.level == l][k] > .5).mean() for l in lv]; ax.plot(range(4), y, m + "-", color=c, lw=2, ms=8, mec="white", mew=1.2); ax.text(3.1, y[-1] + dy, n, va="center", fontsize=10, color=INK)
    ax.set_xticks(range(4), ["no chord", "21 LU below\nthe mix", "15 LU below", "9 LU below"]); ax.set(xlim=(-.2, 4.35), ylim=(-4, 35), ylabel="Human songs flagged, %"); ax.set_title(TITLE["held"], loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(F / "stage_b_held_notes.png"); plt.close(fig)


TITLE = dict(matrix="Only two tools raised flags significantly: a held synth chord, and HTDemucs on one detector", traces="HTDemucs, BigVGAN and Seed-VC leave peaks on one grid. RoFormer leaves none. (Average of 49 vocals)", held="A held synth chord fools the shift-invariant detector, even far below the mix (49 songs)")

if __name__ == "__main__":
    for f in (matrix, traces, held):
        try: f(); print(f.__name__, "drawn")
        except (KeyError, FileNotFoundError, pd.errors.EmptyDataError) as e: print(f.__name__, "waits for", e)
