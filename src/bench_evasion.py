"""Stage A Benchmark 1: Real-Waveform Evasion & Post-Processing Resilience.

Evaluates Fixed-Bin Fourier, SpecTTTra, Full-Track Invariant Cepstral, and Short-Window (3 s) Invariant Cepstral
across 8 real waveform perturbations:
  clean, varispeed (+1%, +3%, -4%), phase-vocoder pitch shift (+1 semitone), phase-vocoder time stretch (+4%),
  continuous tape wow & flutter (+-0.6% oscillating speed), and Opus 64 kbps lossy transcoding.
Writes results/stage_a_evasion.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import subprocess, time
import numpy as np, pandas as pd, librosa, soxr
from sklearn.metrics import roc_auc_score
import material as M, detectors as D, cepstral as C, score as SC, build as B


def perturb(x, sr, kind):
    """Apply a genuine waveform-domain transformation to mono float32 array x at sample rate `sr`."""
    x = np.asarray(x, np.float32)
    if kind == "clean":
        return x
    if kind.startswith("varispeed_"):
        alpha = {"varispeed_+1pct": 1.01, "varispeed_+3pct": 1.03, "varispeed_-4pct": 0.96}[kind]
        # Playing back at alpha * speed scales all frequencies by alpha: resample from sr*alpha -> sr (or sr -> sr/alpha)
        return soxr.resample(x, int(round(sr * alpha)), sr, quality="VHQ")
    if kind == "pitch_shift_+1st":
        return librosa.effects.pitch_shift(x, sr=sr, n_steps=1.0).astype(np.float32)
    if kind == "time_stretch_+4pct":
        return librosa.effects.time_stretch(x, rate=1.04).astype(np.float32)
    if kind == "wow_flutter":
        # 4x oversample -> exact phase-continuous time warp tau(t) = integral alpha(t) dt -> downsample
        up = 4; x_up = soxr.resample(x, sr, sr * up, quality="HQ")
        t = np.arange(len(x_up), dtype=np.float64) / (sr * up)
        alpha_t = 1.0 + 0.0045 * np.sin(2 * np.pi * 0.55 * t) + 0.0015 * np.sin(2 * np.pi * 5.3 * t)
        tau_idx = np.cumsum(alpha_t) - alpha_t[0]
        valid = tau_idx < len(x_up) - 1
        warped = np.interp(tau_idx[valid], np.arange(len(x_up), dtype=np.float64), x_up).astype(np.float32)
        return soxr.resample(warped, sr * up, sr, quality="HQ")
    if kind == "opus_64k":
        peak = max(1.0, float(np.abs(x).max()) / 0.98)
        enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
                              "-c:a", "libopus", "-b:a", "64k", "-f", "ogg", "-"],
                             input=(x / peak).tobytes(), capture_output=True, check=True).stdout
        dec = subprocess.run(["ffmpeg", "-v", "error", "-f", "ogg", "-i", "-", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-"],
                             input=enc, capture_output=True, check=True).stdout
        return (np.frombuffer(dec, np.float32) * peak).astype(np.float32)
    raise ValueError(kind)


def fit_viterbi_models():
    """Calibrate Viterbi drift-tracking models on unperturbed training audio (plus light wow/flutter augmentation on 1/3)."""
    # 1. SONICS 16 kHz (1-7 kHz): 45 train AI + 45 train FMA (20 s excerpts)
    meta = pd.read_csv(M.DATA / "meta" / "sonics_selected.csv")
    ai_files = meta[meta.split == "train"].groupby("algorithm").head(15).file.tolist()
    hu_files = [p.name for p in sorted((M.DATA / "fma" / "train").glob("*.mp3"))[:45]]
    wavs16, y16 = [], []
    for is_ai, folder, names in ((True, "sonics/train", ai_files), (False, "fma/train", hu_files)):
        for k, fn in enumerate(names):
            x, _ = SC.load_song(str(M.DATA / folder / fn), 20)
            if k % 3 == 2: x = M.normalise(perturb(x, M.SR, "wow_flutter"))
            m16, _ = D.to_sonics_format(x)
            wavs16.append(m16); y16.append(is_ai)
    C.fit_viterbi_calibrator("viterbi_sonics", "cepstral_sonics", "fourier_sonics", wavs16, y16, 16000)

    # 2. EnCodec 44.1 kHz (5-16 kHz): 36 train FMA songs (real vs EnCodec, 15 s excerpts)
    tr_fma = sorted((M.DATA / "fma" / "train").glob("*.mp3"))[:36]
    raw_xs = [SC.load_song(str(p), 15)[0] for p in tr_fma]
    enc_xs = [M.normalise(y) for y in B.roundtrip("encodec", raw_xs)]
    wavs44, y44 = [], []
    for k, (rx, ex) in enumerate(zip(raw_xs, enc_xs)):
        if k % 3 == 2:
            rx = M.normalise(perturb(rx, M.SR, "wow_flutter"))
            ex = M.normalise(perturb(ex, M.SR, "wow_flutter"))
        wavs44.extend([rx, ex]); y44.extend([False, True])
    C.fit_viterbi_calibrator("viterbi_codec", "cepstral_codec", "fourier_codec", wavs44, y44, M.SR)
    print("Calibrated Viterbi drift-tracking models: viterbi_sonics, viterbi_codec", flush=True)


PERTURBATIONS = ("clean", "varispeed_+1pct", "varispeed_+3pct", "varispeed_-4pct",
                 "pitch_shift_+1st", "time_stretch_+4pct", "wow_flutter", "opus_64k")


def main():
    t0 = time.time()
    fit_viterbi_models()
    rows = []

    # ---------- Suite 1: Commercial Generators (SONICS test: 60 AI vs 60 Human, 30 s waveforms) ----------
    meta = pd.read_csv(M.DATA / "meta" / "sonics_selected.csv")
    ai_test = meta[meta.split == "test"].groupby("algorithm").head(20)
    fma_test = sorted((M.DATA / "fma" / "test").glob("*.mp3"))[:40]
    mus_test = M.songs("musdb")[:20]

    suite1 = []
    for _, r in ai_test.iterrows():
        suite1.append((True, r.algorithm, SC.load_song(str(M.DATA / "sonics" / "test" / r.file), 30)[0]))
    for p in fma_test:
        suite1.append((False, "human_fma", SC.load_song(str(p), 30)[0]))
    for g in mus_test:
        suite1.append((False, "human_musdb", M.backing(g)[:30 * M.SR]))
    print(f"Loaded Suite 1 (SONICS 1-7 kHz): {len(suite1)} tracks ({sum(x[0] for x in suite1)} AI, {sum(not x[0] for x in suite1)} human)", flush=True)

    for pkind in PERTURBATIONS:
        y_true = []; scores = {k: [] for k in ("fourier_sonics", "spec_g5_mean", "cepstral_sonics", "viterbi_sonics")}
        alphas = []
        for is_ai, grp, wav in suite1:
            y_true.append(is_ai)
            wp = M.normalise(perturb(wav, M.SR, pkind))
            m16, _ = D.to_sonics_format(wp)
            fp16 = D.fingerprint(m16, *D.BANDS["fourier_sonics"])[0]
            scores["fourier_sonics"].append(D.fourier_score("fourier_sonics", fp16))
            scores["spec_g5_mean"].append(float(D.spec_scores("spec_g5", m16, "mps").mean()))
            p_cep, a_hat = C.cepstral_score_fp("cepstral_sonics", fp16)
            scores["cepstral_sonics"].append(p_cep)
            if is_ai: alphas.append(a_hat)
            scores["viterbi_sonics"].append(C.viterbi_score("viterbi_sonics", m16, 16000))
        y_arr = np.array(y_true, bool)
        med_alpha = float(np.median(alphas))
        for det, sc in scores.items():
            s_arr = np.array(sc)
            # Evaluate at default 0.5 and at 95%-specificity (5% human FP calibrated on THIS perturbation's human controls -> ROC/recall@5%FP)
            t_fp5 = float(np.quantile(s_arr[~y_arr], 0.95))
            rows.append(dict(suite="SONICS (Suno/Udio, 1-7 kHz)", perturbation=pkind, detector=det,
                             n_ai=int(y_arr.sum()), n_human=int((~y_arr).sum()),
                             auc=roc_auc_score(y_arr, s_arr),
                             ai_recall_05=float((s_arr[y_arr] > 0.5).mean()),
                             human_fp_05=float((s_arr[~y_arr] > 0.5).mean()),
                             ai_recall_at_5pct_fp=float((s_arr[y_arr] > t_fp5).mean()),
                             median_alpha_hat=med_alpha if "cepstral" in det else np.nan))
        print(f"Suite 1 {pkind:18s} done ({time.time() - t0:.0f}s) | fixed_rec={rows[-4]['ai_recall_05']:.3f} spec_rec={rows[-3]['ai_recall_05']:.3f} cep_rec={rows[-2]['ai_recall_05']:.3f} sw_rec={rows[-1]['ai_recall_05']:.3f} (alpha_hat={med_alpha:.3f})", flush=True)

    # ---------- Suite 2: Wideband Neural Codec (EnCodec 48 kHz vs FMA Human, 5-16 kHz, 40 + 40 held-out 30 s tracks) ----------
    fma_w = [SC.load_song(str(p), 30)[0] for p in sorted((M.DATA / "fma" / "test").glob("*.mp3"))[40:80]]
    enc_w = [M.normalise(y) for y in B.roundtrip("encodec", fma_w)]
    suite2 = [(False, x) for x in fma_w] + [(True, y) for y in enc_w]
    print(f"Loaded Suite 2 (Wideband EnCodec 5-16 kHz): {len(suite2)} tracks", flush=True)

    for pkind in PERTURBATIONS:
        y_true = []; scores = {k: [] for k in ("fourier_codec", "cepstral_codec", "viterbi_codec")}
        alphas = []
        for is_ai, wav in suite2:
            y_true.append(is_ai)
            wp = M.normalise(perturb(wav, M.SR, pkind))
            fp44 = D.fingerprint(wp, *D.BANDS["fourier_codec"])[0]
            scores["fourier_codec"].append(D.fourier_score("fourier_codec", fp44))
            p_cep, a_hat = C.cepstral_score_fp("cepstral_codec", fp44)
            scores["cepstral_codec"].append(p_cep)
            if is_ai: alphas.append(a_hat)
            scores["viterbi_codec"].append(C.viterbi_score("viterbi_codec", wp, M.SR))
        y_arr = np.array(y_true, bool); med_alpha = float(np.median(alphas))
        for det, sc in scores.items():
            s_arr = np.array(sc); t_fp5 = float(np.quantile(s_arr[~y_arr], 0.95))
            rows.append(dict(suite="Wideband EnCodec (5-16 kHz)", perturbation=pkind, detector=det,
                             n_ai=int(y_arr.sum()), n_human=int((~y_arr).sum()),
                             auc=roc_auc_score(y_arr, s_arr),
                             ai_recall_05=float((s_arr[y_arr] > 0.5).mean()),
                             human_fp_05=float((s_arr[~y_arr] > 0.5).mean()),
                             ai_recall_at_5pct_fp=float((s_arr[y_arr] > t_fp5).mean()),
                             median_alpha_hat=med_alpha if "cepstral" in det else np.nan))
        print(f"Suite 2 {pkind:18s} done ({time.time() - t0:.0f}s) | fixed_rec={rows[-3]['ai_recall_05']:.3f} cep_rec={rows[-2]['ai_recall_05']:.3f} sw_rec={rows[-1]['ai_recall_05']:.3f} (alpha_hat={med_alpha:.3f})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(M.ROOT / "results" / "stage_a_evasion.csv", index=False)
    print("\n=== STAGE A EVASION SUMMARY ===")
    print(df.to_string(index=False, float_format="%.3f"))
    print("bench_evasion DONE", flush=True)


if __name__ == "__main__":
    main()
