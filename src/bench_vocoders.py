"""Stage A Benchmark 3: Non-Deconvolutional ISTFT Vocoder Boundary & Phase/Coherence Forensics.

Tests the exact architectural prediction of deconvolution fakeprint theory using matched 24 kHz audio (0-12 kHz):
  1. `human_24k`: held-out human FMA music resampled to 24 kHz
  2. `encodec_48k`: ConvTranspose1d upsampling codec (48 kHz -> 24 kHz)
  3. `encodec_24k`: ConvTranspose1d upsampling codec (`facebook/encodec_24khz`, 12 kbps)
  4. `vocos_encodec_24k`: EXACT SAME discrete EnCodec 24 kHz RVQ tokens decoded by `Vocos` pure ISTFT head (0 ConvTranspose!)
  5. `vocos_mel_24k`: Continuous 100-bin Mel spectrogram decoded by `Vocos` pure ISTFT head (`charactr/vocos-mel-24khz`)

Measures:
  A) Magnitude deconvolution comb prominence Z_comb (5-11.5 kHz): tests whether swapping ConvTranspose1d -> ISTFT erases magnitude fakeprints.
  B) Phase / Group-Delay & Cyclostationary Frame-Boundary Forensics (5-fold grouped CV): tests whether non-deconvolutional
     ISTFT phase reconstruction leaves detectable group-delay dispersion and hop-rate modulation signatures.
Writes results/stage_a_vocoders.csv and results/stage_a_vocoder_spectra.npz.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import time
import numpy as np, pandas as pd, soxr, torch
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import material as M, detectors as D, cepstral as C, score as SC, build as B

SR24 = 24000
FMIN, FMAX = 4000, 11400


def phase_and_modulation_features(x24, sr=SR24):
    """Extract phase-coherence, group-delay dispersion, instantaneous-frequency curvature, and ISTFT hop-cyclostationarity."""
    x24 = np.asarray(x24, np.float32)
    feats = []
    # Multi-resolution complex STFT (one aligned with common 256-hop vocoders, one incommensurate 384-hop)
    for n_fft, hop in ((1024, 256), (1536, 384)):
        f, _, Z = signal.stft(x24, sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
        band = (f >= 3500) & (f <= 11400)
        Zb = Z[band]
        mag = np.abs(Zb) + 1e-8
        w = mag / mag.sum(0, keepdims=True)
        phi = np.angle(Zb)

        # 1. Frequency-derivative of phase (group delay proxy): d_phi / df
        gd = np.angle(Zb[1:] * np.conj(Zb[:-1]))
        w_gd = 0.5 * (w[1:] + w[:-1])
        gd_mean = (w_gd * gd).sum(0)
        gd_std = np.sqrt((w_gd * (gd - gd_mean[None, :]) ** 2).sum(0))
        gd_kurt = ((w_gd * (gd - gd_mean[None, :]) ** 4).sum(0)) / (gd_std ** 4 + 1e-6)

        # 2. Second-order temporal phase acceleration (instantaneous-frequency jitter): d^2 phi / dt^2
        # For a clean sinusoid d^2 phi / dt^2 == 0; neural phase estimation adds frame-to-frame phase jitter!
        dphi_t = np.angle(Zb[:, 1:] * np.conj(Zb[:, :-1]))
        ddphi_t = np.angle(np.exp(1j * (dphi_t[:, 1:] - dphi_t[:, :-1])))
        w_t = w[:, 1:-1]
        if_jitter = (w_t * np.abs(ddphi_t)).sum(0)
        if_var = (w_t * (ddphi_t ** 2)).sum(0)

        # 3. Cross-frequency phase coupling (second mixed difference d^2 phi / df dt)
        mixed = np.angle(np.exp(1j * (gd[:, 1:] - gd[:, :-1])))
        mixed_abs = (w_gd[:, 1:] * np.abs(mixed)).sum(0)

        # 4. Log-magnitude spectral flatness & micro-variance across frames
        log_m = np.log(mag)
        flux = np.abs(np.diff(log_m, axis=1)).mean(0)

        for arr in (gd_std, gd_kurt, if_jitter, if_var, mixed_abs, flux):
            feats.extend([float(np.mean(arr)), float(np.std(arr)), float(np.percentile(arr, 90))])

    # 5. High-frequency Hilbert / band-envelope cyclostationarity at common vocoder frame rates (50-120 Hz, e.g. 24000/256 = 93.75 Hz)
    sos = signal.butter(4, [5000, 11200], btype="bandpass", fs=sr, output="sos")
    xh = signal.sosfiltfilt(sos, x24)
    env = np.abs(signal.hilbert(xh.astype(np.float32)))
    env = env - np.mean(env)
    f_mod, P_mod = signal.welch(env, fs=sr, nperseg=min(len(env), sr * 4))
    mod_band = (f_mod >= 30.0) & (f_mod <= 250.0)
    pm = np.log10(P_mod[mod_band] + 1e-12)
    # Peak-to-median modulation prominence (catches frame-boundary OLA ripple at 93.75 Hz / 75 Hz!)
    mod_prom = float(pm.max() - np.median(pm))
    at_93 = float(pm[np.argmin(np.abs(f_mod[mod_band] - 93.75))] - np.median(pm))
    at_75 = float(pm[np.argmin(np.abs(f_mod[mod_band] - 75.0))] - np.median(pm))
    feats.extend([mod_prom, at_93, at_75])
    return np.array(feats, dtype=np.float32)


def main():
    t0 = time.time()
    from transformers import EncodecModel
    from vocos import Vocos

    dev = "mps"
    torch.backends.mkldnn.enabled = False   # oneDNN LSTM in Vocos' EnCodec encoder raises "could not create a primitive" on Apple CPU
    enc24 = EncodecModel.from_pretrained("facebook/encodec_24khz").to(dev).eval()
    voc_mel = Vocos.from_pretrained("charactr/vocos-mel-24khz").to("cpu").eval()      # torch.istft complex ops run cleanly on CPU
    voc_enc = Vocos.from_pretrained("charactr/vocos-encodec-24khz").to("cpu").eval()

    # Load 60 held-out FMA human tracks (15 s excerpts)
    files = sorted((M.DATA / "fma/test").glob("*.mp3"))[:60]
    xs44 = [SC.load_song(str(p), 15)[0] for p in files]
    xs24 = [M.normalise(soxr.resample(x, M.SR, SR24, quality="VHQ")) for x in xs44]

    # Condition 2: EnCodec 48 kHz (ConvTranspose1d) -> 24 kHz
    enc48_44 = B.roundtrip("encodec", xs44)
    c_enc48 = [M.normalise(soxr.resample(y, M.SR, SR24, quality="VHQ")) for y in enc48_44]

    # Condition 3, 4, 5 at native 24 kHz
    c_enc24, c_voc_enc, c_voc_mel = [], [], []
    bw_id = 3  # 12.0 kbps bandwidth index for 24 kHz models (bandwidths: [1.5, 3.0, 6.0, 12.0])
    with torch.no_grad():
        for x in xs24:
            xt_mps = torch.from_numpy(x)[None, None].to(dev)
            xt_cpu = torch.from_numpy(x)[None]
            # EnCodec 24 kHz (ConvTranspose1d decoder, 12 kbps)
            y_e24 = enc24(xt_mps, bandwidth=12.0).audio_values[0, 0].cpu().numpy()[:len(x)]
            c_enc24.append(M.normalise(y_e24))
            # Vocos-EnCodec 24 kHz (SAME EnCodec RVQ tokens at 12 kbps, decoded by Vocos pure ISTFT head!)
            y_ve = voc_enc(xt_cpu, bandwidth_id=torch.tensor([bw_id]))[0].numpy()[:len(x)]
            c_voc_enc.append(M.normalise(y_ve))
            # Vocos-Mel 24 kHz (100-bin Mel -> ConvNeXt -> pure ISTFT head)
            y_vm = voc_mel(xt_cpu)[0].numpy()[:len(x)]
            c_voc_mel.append(M.normalise(y_vm))
    print(f"Synthesized all 5 matched 24 kHz vocoder conditions (60 tracks each) in {time.time() - t0:.1f}s", flush=True)

    conds = [
        ("human_24k", "True human audio (24 kHz)", "none", xs24),
        ("encodec_48k", "EnCodec 48 kHz -> 24 kHz", "ConvTranspose1d", c_enc48),
        ("encodec_24k", "EnCodec 24 kHz (12 kbps)", "ConvTranspose1d", c_enc24),
        ("vocos_encodec_24k", "Vocos on EnCodec 24k tokens (12 kbps)", "ISTFT (0 ConvTranspose)", c_voc_enc),
        ("vocos_mel_24k", "Vocos on Mel-100 (24 kHz)", "ISTFT (0 ConvTranspose)", c_voc_mel),
    ]

    # Extract 24 kHz fingerprints (4-11.4 kHz) and Phase/Modulation features
    _, freqs24 = D.fingerprint(np.zeros(SR24 * 2, np.float32), SR24, FMIN, FMAX)
    fps = {}; ph_feats = {}
    for key, _, _, wavs in conds:
        fps[key] = np.stack([D.fingerprint(w, SR24, FMIN, FMAX)[0] for w in wavs])
        ph_feats[key] = np.stack([phase_and_modulation_features(w, SR24) for w in wavs])

    # Evaluate:
    # 1. Zero-shot Magnitude Comb Prominence Z_comb (non-mains)
    # 2. Purpose-fitted Magnitude Fingerprint CV AUC (5-fold grouped by song)
    # 3. Purpose-fitted Phase & Modulation Forensics CV AUC (5-fold grouped by song)
    # 4. Combined Magnitude + Phase CV AUC
    groups = np.tile(np.arange(len(xs24)), 2)
    y_pair = np.r_[np.zeros(len(xs24)), np.ones(len(xs24))]
    Z_hu, grids24 = C.comb_periodogram(fps["human_24k"], freqs24, df_min=35.0, df_max=1800.0)
    mask_nm = C.non_mains_mask(grids24)
    z_hu_max = Z_hu[:, mask_nm].max(1)

    rows = []
    for key, label, arch, _ in conds[1:]:
        Z_c, _ = C.comb_periodogram(fps[key], freqs24, df_min=35.0, df_max=1800.0)
        z_c_max = Z_c[:, mask_nm].max(1)
        top_hz = float(grids24[mask_nm][Z_c[:, mask_nm].mean(0).argmax()])
        zs_comb_auc = roc_auc_score(y_pair, np.r_[z_hu_max, z_c_max])

        X_mag = np.r_[fps["human_24k"], fps[key]]
        p_mag = cross_val_predict(LogisticRegression(C=0.5, max_iter=1000), X_mag, y_pair, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
        mag_auc = roc_auc_score(y_pair, p_mag)

        X_ph = np.r_[ph_feats["human_24k"], ph_feats[key]]
        p_ph = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)), X_ph, y_pair, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
        ph_auc = roc_auc_score(y_pair, p_ph)

        p_comb = 0.5 * p_mag + 0.5 * p_ph
        both_auc = roc_auc_score(y_pair, p_comb)

        rows.append(dict(condition=key, label=label, upsampler=arch, n_pairs=len(xs24),
                         median_comb_z=float(np.median(z_c_max)), human_median_comb_z=float(np.median(z_hu_max)),
                         top_comb_hz=top_hz,
                         zeroshot_comb_auc=zs_comb_auc,
                         fitted_magnitude_fp_auc=mag_auc,
                         phase_modulation_auc=ph_auc,
                         combined_auc=both_auc))

    df = pd.DataFrame(rows)
    df.to_csv(M.ROOT / "results/stage_a_vocoders.csv", index=False)
    np.savez(M.ROOT / "results/stage_a_vocoder_spectra.npz", freqs=freqs24, **{k: v.mean(0) for k, v in fps.items()})
    print("\n=== STAGE A VOCODER ARCHITECTURE BOUNDARY ===")
    print(df[["condition", "upsampler", "median_comb_z", "top_comb_hz", "zeroshot_comb_auc", "fitted_magnitude_fp_auc", "phase_modulation_auc", "combined_auc"]].to_string(index=False, float_format="%.3f"))
    print(f"bench_vocoders DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
