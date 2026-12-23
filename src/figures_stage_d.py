"""Stage D figures (STAGE_D_PROTOCOL.md):
1. figures/stage_d_producer_tools.png   : Paired flag-rate change matrix for automated mastering & vocal pitch correction.
2. figures/stage_d_generations.png      : Generational recall matrix from 2024 Suno v3/v3.5/Udio to Suno v4.5/v5/v5.5, modern Udio, and local ACE-Step 3.5B WAVs.
3. figures/stage_d_acestep_forensics.png: Physical 5-16 kHz spectral residual of local ACE-Step 3.5B WAVs (86.13 Hz HiFi-GAN grid) vs Suno v5.5 & AI-referenced Matchering.
"""
import pathlib, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import material as M, detectors as D, figures as G

R, F = M.ROOT / "results", M.ROOT / "figures"
INK, MUTED = "#191919", "#666666"

TOOLS = [
    ("master", "matchering_human", "Matchering 2.0 (human FMA ref, 120 s)"),
    ("master", "matchering_suno", "Matchering 2.0 (Suno v5.5 AI ref, 120 s)"),
    ("master", "ott_loud", "Multiband OTT + -8 LUFS master (120 s)"),
    ("pitch", "melodyne_natural_vocal", "Natural pitch tuning, bare vocal (30 s)"),
    ("pitch", "autotune_hard_vocal", "Hard 0 ms Auto-Tune, bare vocal (30 s)"),
    ("pitch", "melodyne_natural_mix", "Natural pitch tuning, full mix (30 s)"),
    ("pitch", "autotune_hard_mix", "Hard 0 ms Auto-Tune, full mix (30 s)"),
]

DETS = [
    ("spec_a5_mean", "SpecTTTra\nalpha 5 s"),
    ("spec_g5_mean", "SpecTTTra\ngamma 5 s"),
    ("spec_a120", "SpecTTTra\nalpha 120 s"),
    ("spec_g120", "SpecTTTra\ngamma 120 s"),
    ("fourier_sonics", "Fourier,\nSuno/Udio"),
    ("lofcz", "lofcz"),
    ("ast60", "AST\n60 s"),
    ("fourier_codec", "Fourier,\ncodec"),
    ("cepstral_codec", "Shift-inv.,\ncodec"),
    ("wf_decoder_comb", "WhyFlagged\ndecoder comb"),
]


def producer_matrix():
    t = pd.read_csv(R / "stage_d_tests.csv").set_index(["set", "test", "detector"])
    rows = [q for q in TOOLS if (t.index.get_level_values(0) == q[0]).any()]
    fig, ax = plt.subplots(figsize=(12.6, 0.48 * len(rows) + 2.1))
    cm = plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fd", "#9dc8f7", "#338ced", "#1757ac"])

    for i, (s, c, _) in enumerate(rows):
        for j, (k, _) in enumerate(DETS):
            if (s, c, k) not in t.index:
                ax.text(j, i, "\u2013", ha="center", va="center", color=MUTED)
                continue
            q = t.loc[(s, c, k)]
            sig = bool(q.p_holm < 0.05 and q["diff"] > 0)
            col = cm(min(1.0, float(q["diff"]) / 0.5)) if sig else "#f4f4f4"
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.45), 0.96, 0.90, color=col, lw=0))
            v = 100.0 * float(q["diff"])
            dark = sig and q["diff"] > 0.22
            txt = ("0" if abs(v) < 0.05 else f"{v:+.0f}" if abs(v) >= 9.95 else f"{v:+.1f}").replace("-", "\u2212")
            if not bool(q.gate):
                txt += "*"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if dark else INK, fontsize=10, fontweight="bold" if sig else "normal")

    # Subtle separator between mastering (120 s) and pitch correction (30 s)
    if any(r[0] == "master" for r in rows) and any(r[0] == "pitch" for r in rows):
        n_m = sum(1 for r in rows if r[0] == "master")
        ax.axhline(n_m - 0.5, color="#ffffff", lw=2.5)

    ax.set(xlim=(-0.5, len(DETS) - 0.5), ylim=(len(rows) - 0.5, -0.5))
    ax.set_xticks(range(len(DETS)), [d for _, d in DETS])
    ax.set_yticks(range(len(rows)), [q[2] for q in rows])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for e in ax.spines.values():
        e.set_visible(False)

    fig.text(0.01, 0.01,
             "Change in percentage points of human tracks flagged vs. the same music untouched (n = 135 songs for mastering; n = 49 singing excerpts for pitch).\n"
             "Blue: statistically significant increase (exact McNemar, Holm-adjusted p < 0.05). *: detector did not pass the quality gate.",
             fontsize=8.8, color=MUTED)
    fig.suptitle("Automated mastering and vocal pitch correction: paired false-flag shift across 9 detectors + WhyFlagged",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(F / "stage_d_producer_tools.png")
    plt.close(fig)


def generations_matrix():
    m = pd.read_csv(R / "stage_d_modern.csv")
    # Use 120 s window for full songs, and unlooped 30 s window row for ACE-Step 3.5B (plus 120 s if desired — let's check both or show 120 s for full songs and 30 s native for ACE-Step, clearly labeled!)
    rows_spec = [
        ("120 s", "2024_chirp-v3", "Suno v3 (2024 SONICS, 120 s)"),
        ("120 s", "2024_chirp-v3.5", "Suno v3.5 (2024 SONICS, 120 s)"),
        ("120 s", "2024_udio-120s", "Udio (2024 SONICS, 120 s)"),
        ("120 s", "suno_v4_5", "Suno v4.5 chirp-auk (n = 40, 120 s)"),
        ("120 s", "suno_v5", "Suno v5 chirp-crow (n = 40, 120 s)"),
        ("120 s", "suno_v5_5", "Suno v5.5 chirp-fenix (n = 40, 120 s)"),
        ("120 s", "udio_modern", "Udio stereo modern (n = 40, 120 s)"),
        ("30 s", "acestep_wav", "ACE-Step 3.5B local WAV (n = 30, 30 s)"),
        ("120 s", "human_fma", "Human FMA control (false-alarm rate)"),
        ("120 s", "human_musdb", "Human MUSDB control (false-alarm rate)"),
    ]
    idx_df = m.set_index(["window", "generator", "detector"])
    rows = [r for r in rows_spec if any((r[0], r[1], k) in idx_df.index for k, _ in DETS)]

    fig, ax = plt.subplots(figsize=(12.6, 0.48 * len(rows) + 2.2))
    cm_ai = plt.matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#f5f5f5", "#cbead6", "#4db88a", "#007a5a"])
    cm_fp = plt.matplotlib.colors.LinearSegmentedColormap.from_list("r", ["#f5f5f5", "#fde2cf", "#f47230"])

    for i, (win, gen, _) in enumerate(rows):
        is_human = gen.startswith("human_")
        for j, (k, _) in enumerate(DETS):
            if (win, gen, k) not in idx_df.index:
                ax.text(j, i, "\u2013", ha="center", va="center", color=MUTED)
                continue
            rate = float(idx_df.loc[(win, gen, k), "rate"])
            col = cm_fp(min(1.0, rate / 0.25)) if is_human else cm_ai(rate)
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.45), 0.96, 0.90, color=col, lw=0))
            dark = (not is_human) and rate >= 0.58
            pct = f"{100 * rate:.0f}%"
            ax.text(j, i, pct, ha="center", va="center",
                    color="white" if dark else INK, fontsize=10,
                    fontweight="bold" if ((not is_human and rate >= 0.5) or (is_human and rate > 0.1)) else "normal")

    ax.axhline(2.5, color="#ffffff", lw=2.5)
    ax.axhline(len(rows) - 2.5, color="#ffffff", lw=2.5)
    ax.set(xlim=(-0.5, len(DETS) - 0.5), ylim=(len(rows) - 0.5, -0.5))
    ax.set_xticks(range(len(DETS)), [d for _, d in DETS])
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for e in ax.spines.values():
        e.set_visible(False)

    fig.text(0.01, 0.01,
             "Share of tracks flagged at threshold 0.5 (%). Top block: 2024 SONICS test set (shipped at 16 kHz mono, below WhyFlagged's 5-16 kHz band).\n"
             "Middle block: 2025-2026 44.1/48 kHz generators. Bottom block: held-out human controls (desired = 0%).",
             fontsize=8.8, color=MUTED)
    fig.suptitle("Generational detector benchmark: 2024 Suno/Udio detectors vs. Suno v4.5-v5.5, modern Udio, and ACE-Step 3.5B",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(F / "stage_d_generations.png")
    plt.close(fig)


def acestep_forensics():
    _, f = D.fingerprint(np.zeros(2 * M.SR, np.float32), *D.BANDS["fourier_codec"])
    d_mod = pd.read_csv(R / "stage_d/modern_gen30_cpu.csv")
    X_mod = np.load(M.DATA / "fp/stage_d_modern_gen30.npz")["X"]

    d_mas = pd.read_csv(R / "stage_d/master_cpu.csv")
    X_mas = np.load(M.DATA / "fp/stage_d_master.npz")["X"]

    fig, axs = plt.subplots(3, 1, figsize=(11.5, 6.8), sharex=True)

    # Panel 1: ACE-Step 3.5B mean 5-16 kHz residual + 86.13 Hz grid ticks
    ace_mask = (d_mod.cond == "acestep_wav").values
    y_ace = X_mod[ace_mask].mean(0)
    y_ace = y_ace - np.median(y_ace)
    step = 44100.0 / 512.0
    axs[0].plot(f / 1000.0, y_ace, color=G.AQUA, lw=0.9)
    ticks = np.arange(np.ceil(5000.0 / step), 16000.0 // step + 1) * step / 1000.0
    axs[0].plot(ticks, np.full(len(ticks), float(y_ace.max()) * 1.08 + 0.04), "|", color=MUTED, ms=5, mew=0.7)
    ace_rate = 100.0 * d_mod.loc[ace_mask, "wf_decoder_comb"].mean()
    axs[0].set_title(f"ACE-Step-v1-3.5B local 44.1 kHz WAVs (n = 30): ADaMoSHiFiGANV1 leaves peaks every {step:.2f} Hz (44,100 / 512) — WhyFlagged catches {ace_rate:.0f}%",
                     loc="left", fontsize=10.3)

    # Panel 2: Suno v5.5 mean 5-16 kHz residual + 200 Hz (48,000 / 240; 400 Hz harmonic) grid ticks
    s55_mask = (d_mod.cond == "suno_v5_5").values
    y_s55 = X_mod[s55_mask].mean(0)
    y_s55 = y_s55 - np.median(y_s55)
    step_suno = 200.0
    axs[1].plot(f / 1000.0, y_s55, color=G.ORANGE, lw=0.9)
    ticks_suno = np.arange(np.ceil(5000.0 / step_suno), 16000.0 // step_suno + 1) * step_suno / 1000.0
    axs[1].plot(ticks_suno, np.full(len(ticks_suno), float(y_s55.max()) * 1.08 + 0.03), "|", color=MUTED, ms=5, mew=0.8)
    s55_rate = 100.0 * d_mod.loc[s55_mask, "wf_decoder_comb"].mean()
    axs[1].set_title(f"Suno v5.5 chirp-fenix 48 kHz stereo (n = 40): peaks every 200 Hz (48,000 / 240) — WhyFlagged catches {s55_rate:.0f}% zero-shot via 400 Hz teeth",
                     loc="left", fontsize=10.3)

    # Panel 3: Matchering 2.0 against Suno v5.5 minus untouched human mix
    y_m_diff = X_mas[(d_mas.cond == "matchering_suno").values].mean(0) - X_mas[(d_mas.cond == "untouched").values].mean(0)
    axs[2].plot(f / 1000.0, y_m_diff, color=G.BLUE, lw=0.9)
    axs[2].axhline(0, color=MUTED, lw=0.6, ls="--")
    ms_rate = 100.0 * d_mas.loc[d_mas.cond == "matchering_suno", "wf_decoder_comb"].mean()
    axs[2].set_title(f"Human mixes mastered to a Suno v5.5 reference via Matchering 2.0 minus untouched human mixes (n = 135; WhyFlagged decoder comb rate: {ms_rate:.0f}%)",
                     loc="left", fontsize=10.3)

    for ax in axs:
        ax.set_xlim(5.0, 16.0)
        ax.tick_params(length=0)
        ax.yaxis.grid(True, color=G.GRID, lw=0.8)
    axs[-1].set_xlabel("Frequency, kHz")
    fig.supylabel("Mean 5-16 kHz spectral residual (centred)", fontsize=10, color=MUTED)
    fig.suptitle("Physical 5-16 kHz forensics: open vocoder stride grids vs. Suno v5.5 and AI-referenced mastering",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0.01, 0, 1, 0.98))
    fig.savefig(F / "stage_d_acestep_forensics.png")
    plt.close(fig)


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    for fn in (producer_matrix, generations_matrix, acestep_forensics):
        try:
            fn()
            print(f"[figures_stage_d] {fn.__name__} saved", flush=True)
        except Exception as e:
            print(f"[figures_stage_d] {fn.__name__} skipped ({type(e).__name__}: {e})", flush=True)
