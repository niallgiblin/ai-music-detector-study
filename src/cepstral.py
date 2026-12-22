"""Stage A (Layer 2): Pitch-, Varispeed- & Drift-Invariant Cepstral / Log-Frequency Comb Forensics.

Solves three limitations of fixed-bin Fourier fakeprint classifiers:
1. Pitch / varispeed evasion (f -> alpha * f): resamples residual spectra onto log-frequency u = ln(f), turning any
   multiplicative frequency scaling into a rigid 1D translation shift delta = ln(alpha), evaluated across all shifts
   simultaneously via FFT cross-correlation (recovering both P(AI) and estimated shift ratio alpha_hat).
2. Zero-shot periodic comb detection & physical source attribution: vectorized ultra-fine comb-grid folding G(delta_f)
   reads off exact stride spacings in Hz and distinguishes 50/60 Hz mains pickup hum & 1/2 kHz USB clock tones from
   4^k stem-separator grids (HTDemucs) and neural codec/vocoder deconvolution combs.
3. Time-varying wow/flutter & hybrid human-AI localization: short-window (2-4 s) analysis tracks drifting combs per
   frame and localizes synthetic segments inside mostly-human mixes.
"""
import pathlib, functools
from collections import defaultdict
import numpy as np
from scipy import signal, interpolate, ndimage
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
import detectors as D

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "results" / "models"


# ---------- 1. Fast Vectorized Ultra-Fine Comb-Grid Periodogram ----------
@functools.lru_cache(16)
def _comb_plan(fmin, fmax, n_bins, df_bin, df_min=35.0, df_max=2500.0):
    """Precompute grouped tooth-index matrices by tooth count L so 12,000+ grids evaluate via vectorized NumPy gathers."""
    eps = (df_bin / fmax) * 1.6                                 # <= 1.6 bins max drift at fmax; paired with 3-bin local max
    n_grids = int(np.ceil(np.log(df_max / df_min) / eps))
    grids = np.geomspace(df_min, df_max, n_grids)
    by_len_zero = defaultdict(list)
    by_len_half = defaultdict(list)                             # half-period phase (odd harmonics: (k + 0.5) * step)
    for j, step in enumerate(grids):
        ks0 = np.arange(np.ceil(fmin / step), fmax // step + 1) * step
        if len(ks0) >= 4:
            idx0 = np.clip(np.round((ks0 - fmin) / df_bin).astype(np.int32), 0, n_bins - 1)
            by_len_zero[len(ks0)].append((j, idx0))
        ks5 = (np.arange(np.ceil(fmin / step - 0.5), np.floor(fmax / step - 0.5) + 1) + 0.5) * step
        if len(ks5) >= 4:
            idx5 = np.clip(np.round((ks5 - fmin) / df_bin).astype(np.int32), 0, n_bins - 1)
            by_len_half[len(ks5)].append((j, idx5))
    pack = lambda d: [(np.array([j for j, _ in v], np.int32), np.stack([ix for _, ix in v])) for v in d.values()]
    return grids.astype(np.float32), pack(by_len_zero), pack(by_len_half)


def comb_periodogram(X, freqs, df_min=35.0, df_max=2500.0, include_half_phase=False):
    """Vectorized zero-origin (and optional half-period odd-harmonic) comb contrast Z(delta_f) for X (n_items, n_bins)."""
    X = np.atleast_2d(np.asarray(X, np.float32))
    df_bin = float(freqs[1] - freqs[0]); fmin, fmax = float(freqs[0]), float(freqs[-1])
    grids, plan0, plan5 = _comb_plan(round(fmin, 4), round(fmax, 4), X.shape[1], round(df_bin, 6), df_min, df_max)
    X_loc = ndimage.maximum_filter1d(X, size=3, axis=1)
    G0 = np.zeros((len(X), len(grids)), np.float32)
    for js, idx_mat in plan0:
        G0[:, js] = X_loc[:, idx_mat].mean(-1)
    med0 = ndimage.median_filter(G0, size=(1, 61))
    mad0 = ndimage.median_filter(np.abs(G0 - med0), size=(1, 61)) * 1.4826 + 1e-5
    Z0 = (G0 - med0) / mad0
    if not include_half_phase:
        return Z0, grids
    G5 = np.zeros((len(X), len(grids)), np.float32)
    for js, idx_mat in plan5:
        G5[:, js] = X_loc[:, idx_mat].mean(-1)
    med5 = ndimage.median_filter(G5, size=(1, 61))
    mad5 = ndimage.median_filter(np.abs(G5 - med5), size=(1, 61)) * 1.4826 + 1e-5
    Z5 = (G5 - med5) / mad5
    return Z0, Z5, grids


# ---------- 2. Mains / USB Masking & Physical Source Attribution ----------
MAINS_FUNDAMENTALS = (50.0, 60.0, 100.0, 120.0, 150.0, 180.0, 240.0)
USB_CLOCKS = (1000.0, 2000.0)
DEMUCS_44K_GRIDS = (44100.0 / 1024, 44100.0 / 256, 44100.0 / 64, 44100.0 / 16)  # 43.07, 172.27, 689.06, 2756.25 Hz


def non_mains_mask(grids, tol=0.012):
    """Boolean mask of comb spacings NOT sitting on 50/60 Hz mains harmonics or 1/2 kHz USB interface clock grids."""
    keep = np.ones(len(grids), dtype=bool)
    for h in (50.0, 60.0, 100.0, 120.0, 1000.0, 2000.0):
        keep &= np.abs(grids - h) / h > tol
    return keep


def attribute_spectrum(fp, freqs, z_thresh=6.8):
    """Classify a single 5-16 kHz residual fingerprint into physical comb origin + diagnostic metrics."""
    Z0, Z5, grids = comb_periodogram(fp[None, :], freqs, df_min=40.0, df_max=2500.0, include_half_phase=True)
    z0, z5 = Z0[0], Z5[0]

    def peak_near(arr, targets, tol=0.012):
        best = 0.0; best_f = 0.0
        for t in targets:
            m = np.abs(grids - t) / t <= tol
            if m.any() and float(arr[m].max()) > best:
                best = float(arr[m].max()); best_f = float(grids[m][arr[m].argmax()])
        return best, best_f

    # 1. Odd-harmonic or fundamental 50/60 Hz mains hum (e.g. 120k + 60 Hz => half-phase of 120 Hz, or 50/60/100/120 Hz zero-phase)
    z_mains_odd, f_mains_odd = peak_near(z5, (100.0, 120.0), tol=0.012)
    z_mains_0, f_mains_0 = peak_near(z0, (50.0, 60.0, 100.0, 120.0), tol=0.012)
    z_usb, f_usb = peak_near(z0, USB_CLOCKS, tol=0.008)
    z_hw = max(z_mains_odd, z_mains_0, z_usb)

    # 2. HTDemucs 4^k multi-scale stride signature (simultaneous peaks at 172.27, 689.06, or 43.07 Hz, allowing pitch shift alpha!)
    # Check scale-invariant 4x ratio coherence: Z0(s) and Z0(4*s) both elevated!
    log_step = float(np.log(grids[1] / grids[0]))
    shift_4x = int(round(np.log(4.0) / log_step))
    shift_16x = int(round(np.log(16.0) / log_step))
    z_4x_pair = np.zeros_like(z0)
    if shift_16x < len(z0):
        # Geometric/minimum co-occurrence of s, 4s, 16s (characteristic of 4-stride ConvTranspose stacks like HTDemucs)
        z_4x_pair[:len(z0) - shift_16x] = np.minimum(z0[:len(z0) - shift_16x],
                                                     0.5 * (z0[shift_4x: len(z0) - shift_16x + shift_4x] + z0[shift_16x:]))
    z_demucs_exact, _ = peak_near(z0, DEMUCS_44K_GRIDS[:3], tol=0.01)
    z_demucs = max(z_demucs_exact, float(z_4x_pair.max()) * 1.35)

    # 3. Non-hardware, non-Demucs neural codec / vocoder comb
    clean_mask = non_mains_mask(grids, tol=0.015)
    for d_hz in DEMUCS_44K_GRIDS:
        clean_mask &= np.abs(grids - d_hz) / d_hz > 0.012
    z_voc = float(z0[clean_mask].max())
    f_voc = float(grids[clean_mask][z0[clean_mask].argmax()])

    # Decision hierarchy: neural codec comb overrides background hum if codec comb itself exceeds threshold!
    if z_voc >= z_thresh and z_voc >= z_demucs * 0.95:
        label = "neural_codec_vocoder"
        dom_f, dom_z = f_voc, z_voc
    elif z_demucs >= z_thresh:
        label = "stem_separator"
        dom_f, dom_z = 172.3, z_demucs
    elif z_hw >= z_thresh:
        label = "hardware_hum_clock"
        dom_f = f_mains_odd if z_mains_odd >= max(z_mains_0, z_usb) else (f_mains_0 if z_mains_0 >= z_usb else f_usb)
        dom_z = z_hw
    else:
        label = "clean_human"
        dom_f, dom_z = f_voc, z_voc

    return dict(label=label, dominant_hz=dom_f, dominant_z=dom_z,
                z_vocoder=z_voc, f_vocoder=f_voc, z_separator=z_demucs, z_hardware=z_hw)


# ---------- 3. Log-Frequency Scale-Invariant Matched Filter + Comb Classifier ----------
def to_log_freq(X, freqs, n_u=16384):
    """Resample linear-Hz fingerprints X (n_items, n_bins) onto uniform log-Hz u = ln(f)."""
    X = np.atleast_2d(np.asarray(X, np.float32))
    u_grid = np.linspace(np.log(freqs[0]), np.log(freqs[-1]), n_u)
    du = float(u_grid[1] - u_grid[0])
    f_at_u = np.exp(u_grid)
    idx = np.searchsorted(freqs, f_at_u).clip(1, len(freqs) - 1)
    t = ((f_at_u - freqs[idx - 1]) / (freqs[idx] - freqs[idx - 1])).astype(np.float32)
    R = (1.0 - t)[None, :] * X[:, idx - 1] + t[None, :] * X[:, idx]
    R = R - ndimage.uniform_filter1d(R, size=129, axis=1)
    R = R / (1e-6 + np.linalg.norm(R, axis=1, keepdims=True))
    return R.astype(np.float32), du


def _xcorr_features(R, W, du, max_shift_pct=0.14):
    """Compute shift-invariant peak correlation, peak sharpness z-score, and estimated scale alpha_hat."""
    n_u = R.shape[1]; n_fft = 1 << int(np.ceil(np.log2(n_u * 2)))
    max_lag = int(np.ceil(np.log(1.0 + max_shift_pct) / du))
    FR = np.fft.rfft(R, n=n_fft, axis=1)
    FW = np.fft.rfft(W, n=n_fft, axis=1)
    lags = np.arange(-max_lag, max_lag + 1)
    feats = []
    alpha_hat = np.ones(len(R), np.float32)
    for k in range(len(W)):
        xc = np.fft.irfft(FR * np.conj(FW[k])[None, :], n=n_fft, axis=1)
        win_xc = np.concatenate([xc[:, -max_lag:], xc[:, :max_lag + 1]], axis=1)
        arg = win_xc.argmax(1)
        peak = win_xc[np.arange(len(R)), arg]
        if k == 0:
            alpha_hat = np.exp(lags[arg] * du).astype(np.float32)
        bg_med = np.median(win_xc, axis=1)
        bg_mad = np.median(np.abs(win_xc - bg_med[:, None]), axis=1) * 1.4826 + 1e-6
        z_peak = (peak - bg_med) / bg_mad
        feats.append(np.c_[peak, z_peak])
    return np.hstack(feats).astype(np.float32), alpha_hat


def invariant_features(X, freqs, W, du, df_min=35.0, df_max=2000.0):
    """Full scale-invariant feature vector: Log-freq matched-filter bank + non-mains fine comb statistics."""
    R, _ = to_log_freq(X, freqs, n_u=W.shape[1])
    xc_f, alpha_hat = _xcorr_features(R, W, du)
    Z0, grids = comb_periodogram(X, freqs, df_min=df_min, df_max=df_max, include_half_phase=False)
    Z_clean = Z0[:, non_mains_mask(grids)]
    comb_f = np.c_[Z_clean.max(1), np.percentile(Z_clean, [99.9, 99.5, 99.0, 95.0], axis=1).T].astype(np.float32)
    return np.hstack([xc_f, comb_f]), alpha_hat


def fit_cepstral_model(name, X_train, y_train, freqs, n_clusters=4, df_min=35.0, df_max=2000.0):
    """Fit log-frequency template bank W + logistic meta-classifier and save to results/models/<name>.npz."""
    MODELS.mkdir(parents=True, exist_ok=True)
    y_train = np.asarray(y_train, dtype=bool)
    R_tr, du = to_log_freq(X_train, freqs)
    ridge = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1500).fit(R_tr, y_train)
    templates = [ridge.coef_[0].astype(np.float32) / (np.linalg.norm(ridge.coef_[0]) + 1e-6)]
    km = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(R_tr[y_train])
    hu_mean = R_tr[~y_train].mean(0)
    for k in range(n_clusters):
        w = km.cluster_centers_[k] - hu_mean
        templates.append((w / (np.linalg.norm(w) + 1e-6)).astype(np.float32))
    W = np.stack(templates)
    F_tr, _ = invariant_features(X_train, freqs, W, du, df_min=df_min, df_max=df_max)
    mu = F_tr.mean(0); sd = F_tr.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500).fit((F_tr - mu) / sd, y_train)
    np.savez(MODELS / f"{name}.npz", W=W, du=du, freqs=freqs.astype(np.float32),
             df_min=df_min, df_max=df_max, mu=mu.astype(np.float32), sd=sd.astype(np.float32),
             coef=clf.coef_[0].astype(np.float32), intercept=float(clf.intercept_[0]))
    return MODELS / f"{name}.npz"


@functools.lru_cache(8)
def _load_cepstral(name):
    d = np.load(MODELS / f"{name}.npz")
    return {k: d[k] for k in d.files}


def cepstral_score_fp(name, X):
    """Return (probabilities, alpha_hat) for fingerprint matrix X (n_items, n_bins) or single vector (n_bins,)."""
    single = X.ndim == 1
    X2 = X[None, :] if single else X
    m = _load_cepstral(name)
    F, alpha_hat = invariant_features(X2, m["freqs"], m["W"], float(m["du"]), float(m["df_min"]), float(m["df_max"]))
    logits = (((F - m["mu"]) / m["sd"]) @ m["coef"] + float(m["intercept"])).astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    return (float(probs[0]), float(alpha_hat[0])) if single else (probs.astype(np.float32), alpha_hat)


# ---------- 4. Short-Window Time Tracker & Viterbi Drift Tracker (Wow/Flutter & Hybrid Localization) ----------
def viterbi_raw_features(x, sr, model_name, band_key, n_fft=None, hop=None, max_shift_pct=0.07, max_step_bins=None):
    """Dynamic-programming (Viterbi) trajectory tracker in (time, log-frequency shift) space:
    Integrates coherent template correlation along unknown continuous pitch/speed drift delta(t) = ln(alpha(t)),
    defeating continuous analog tape wow & flutter that smears long-window STFT averages.
    """
    m = _load_cepstral(model_name)
    sr_band, fmin, fmax = D.BANDS[band_key]
    if sr != sr_band:
        import soxr
        x = soxr.resample(np.asarray(x, np.float32), sr, sr_band, quality="HQ")
    else:
        x = np.asarray(x, np.float32)
    if n_fft is None:
        n_fft = 4096 if sr_band >= 32000 else 2048             # ~93-128 ms frame (~46-64 ms Hann mainlobe)
    if hop is None:
        hop = n_fft // 4                                        # ~23-32 ms step
    _, _, S = signal.stft(x, sr_band, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False, scaling="spectrum")
    P_db = 10.0 * np.log10(np.clip(np.abs(S) ** 2 * (n_fft / 2) ** 2, 1e-10, 1e6))
    f = np.linspace(0, sr_band / 2, len(P_db)); keep = (f > fmin) & (f < fmax)
    fb = f[keep]; cb = P_db[keep].T                             # (T, B)
    win = max(5, int(round(30.0 / (sr_band / n_fft))))
    env = ndimage.uniform_filter1d(ndimage.minimum_filter1d(cb, size=win, axis=1), size=win, axis=1)
    fp_t = np.clip(cb - np.maximum(env, -45.0), 0.0, 5.0).astype(np.float32)

    W = m["W"]; du = float(m["du"]); n_u = W.shape[1]
    if max_step_bins is None:
        # Allow up to ~2.2% frequency slew per second across hop_s = hop / sr_band
        max_step_bins = max(3, int(np.ceil((0.022 * (hop / sr_band)) / du)))
    u_grid = np.linspace(np.log(m["freqs"][0]), np.log(m["freqs"][-1]), n_u)
    f_u = np.exp(u_grid)
    idx = np.searchsorted(fb, f_u).clip(1, len(fb) - 1)
    tw = ((f_u - fb[idx - 1]) / (fb[idx] - fb[idx - 1])).astype(np.float32)
    R = (1.0 - tw)[None, :] * fp_t[:, idx - 1] + tw[None, :] * fp_t[:, idx]
    R = R - ndimage.uniform_filter1d(R, size=129, axis=1)
    R = R / (1e-6 + np.linalg.norm(R, axis=1, keepdims=True))

    n_cfft = 1 << int(np.ceil(np.log2(n_u * 2)))
    max_lag = int(np.ceil(np.log(1.0 + max_shift_pct) / du))
    FR = np.fft.rfft(R, n=n_cfft, axis=1)
    FW = np.fft.rfft(W, n=n_cfft, axis=1)
    feats = []
    for k in range(len(W)):
        xc = np.fft.irfft(FR * np.conj(FW[k])[None, :], n=n_cfft, axis=1)
        grid = np.concatenate([xc[:, -max_lag:], xc[:, :max_lag + 1]], axis=1)
        med = np.median(grid, axis=1, keepdims=True)
        mad = np.median(np.abs(grid - med), axis=1, keepdims=True) * 1.4826 + 1e-6
        Z = (grid - med) / mad
        dp = Z[0].copy()
        for t_i in range(1, len(Z)):
            dp = ndimage.maximum_filter1d(dp, size=2 * max_step_bins + 1) + Z[t_i]
        feats.extend([float(dp.max() / len(Z)), float(Z.mean(0).max())])
    return np.array(feats, dtype=np.float32)


def fit_viterbi_calibrator(cal_name, base_model, band_key, wavs, labels, sr):
    F = np.stack([viterbi_raw_features(w, sr, base_model, band_key) for w in wavs])
    y = np.asarray(labels, dtype=bool)
    mu = F.mean(0); sd = F.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit((F - mu) / sd, y)
    np.savez(MODELS / f"{cal_name}.npz", base_model=base_model, band_key=band_key,
             mu=mu.astype(np.float32), sd=sd.astype(np.float32),
             coef=clf.coef_[0].astype(np.float32), intercept=float(clf.intercept_[0]))
    _load_cepstral.cache_clear()


def viterbi_score(cal_name, x, sr):
    c = _load_cepstral(cal_name)
    f = viterbi_raw_features(x, sr, str(c["base_model"]), str(c["band_key"]))
    logit = float(((f - c["mu"]) / c["sd"]) @ c["coef"] + float(c["intercept"]))
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))


def sliding_window_scores(x, sr, model_name, band_key, win_s=4.0, hop_s=2.0, agg_q=0.80):
    """Score overlapping short windows across waveform x (at `sr` Hz) to localize hybrid AI stems in time."""
    sr_band, fmin, fmax = D.BANDS[band_key]
    if sr != sr_band:
        import soxr
        x = soxr.resample(np.asarray(x, np.float32), sr, sr_band, quality="HQ")
    else:
        x = np.asarray(x, np.float32)
    win_n = int(round(win_s * sr_band)); hop_n = int(round(hop_s * sr_band))
    if len(x) <= win_n:
        starts = [0]
    else:
        starts = list(range(0, len(x) - win_n + 1, hop_n))
    fps = []
    centers = []
    for i0 in starts:
        seg = x[i0: i0 + win_n]
        if len(seg) < D.N_FFT:
            seg = np.pad(seg, (0, D.N_FFT - len(seg)))
        fps.append(D.fingerprint(seg, sr_band, fmin, fmax)[0])
        centers.append((i0 + 0.5 * len(seg)) / sr_band)
    fps = np.stack(fps)
    probs, alphas = cepstral_score_fp(model_name, fps)
    track_score = float(np.quantile(probs, agg_q)) if len(probs) >= 3 else float(probs.mean())
    return dict(track_score=track_score, window_scores=probs, window_alphas=alphas, window_centers_s=np.array(centers, np.float32))


if __name__ == "__main__":
    import time, pandas as pd
    t0 = time.time()
    _, f44 = D.fingerprint(np.zeros(44100 * 2, np.float32), *D.BANDS["fourier_codec"])
    d_cod = np.load(ROOT / "data/fp/codec_songs.npz"); tr = d_cod["meta"][:, 0] == "train"
    fit_cepstral_model("cepstral_codec", d_cod["X"][tr], d_cod["meta"][tr, 2] != "real", f44, n_clusters=3, df_min=40.0, df_max=2500.0)
    p_cod, _ = cepstral_score_fp("cepstral_codec", d_cod["X"][~tr])
    y_cod = d_cod["meta"][~tr, 2] != "real"

    _, f16 = D.fingerprint(np.zeros(16000 * 2, np.float32), *D.BANDS["fourier_sonics"])
    X_tr = np.load(ROOT / "data/fp/train.npz")["fourier_sonics"]; s_tr = pd.read_csv(ROOT / "results/scores_train.csv")
    fit_cepstral_model("cepstral_sonics", X_tr, s_tr.set == "ai_sonics", f16, n_clusters=4, df_min=35.0, df_max=1500.0)
    X_ct = np.load(ROOT / "data/fp/controls.npz")["fourier_sonics"]; s_ct = pd.read_csv(ROOT / "results/scores_controls.csv")
    p_son, _ = cepstral_score_fp("cepstral_sonics", X_ct)
    y_son = (s_ct.set == "ai_sonics").values

    from sklearn.metrics import roc_auc_score
    print(f"Fitted & scored both Cepstral models in {time.time() - t0:.2f}s")
    print(f"  cepstral_codec  held-out FMA vs EnCodec: AUC={roc_auc_score(y_cod, p_cod):.4f}, EnCodec_rec={(p_cod[y_cod]>0.5).mean():.3f}, Human_FP={(p_cod[~y_cod]>0.5).mean():.3f}")
    print(f"  cepstral_sonics SONICS controls:         AUC={roc_auc_score(y_son, p_son):.4f}, AI_rec={(p_son[y_son]>0.5).mean():.3f}, Human_FP={(p_son[~y_son]>0.5).mean():.3f}")
