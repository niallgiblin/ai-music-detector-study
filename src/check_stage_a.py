"""Controls that decide what the Stage A tables mean. Each part is independent; run them side by side.

    python src/check_stage_a.py generations   does the SONICS suite read AI, or one MP3 generation more than the human songs had?
    python src/check_stage_a.py codecs        do the *fitted* vocoder tests read a neural vocoder, or any lossy processing at all?
    python src/check_stage_a.py ceiling       can the 4 s tracker localise anything? Whole mix and bare guitar through EnCodec, 45-75 s
    python src/check_stage_a.py wobble        the drift tracker was calibrated on the very wow and flutter it is tested on: try others
Writes results/check_stage_a_<part>.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, subprocess, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soxr
from scipy import signal
from sklearn.metrics import roc_auc_score
import material as M, detectors as D, cepstral as C

WORKERS = int(os.environ.get("WORKERS", 3)); OUT = M.ROOT / "results"


def _gen_job(a):
    """One 30 s song, perturbed with and without a first SONICS-format generation. AI songs already carry theirs."""
    import score as SC, bench_evasion as E
    is_ai, src, kind, pre = a
    x = M.backing(src)[:30 * M.SR] if kind_is_song(src) else SC.load_song(src, 30)[0]
    if pre: x = M.normalise(soxr.resample(D.to_sonics_format(x)[0], 16000, M.SR, quality="VHQ"))
    m16 = D.to_sonics_format(M.normalise(E.perturb(x, M.SR, kind)))[0]
    fp = D.fingerprint(m16, *D.BANDS["fourier_sonics"])[0]
    return is_ai, kind, pre, D.fourier_score("fourier_sonics", fp), C.cepstral_score_fp("cepstral_sonics", fp)[0], m16


kind_is_song = lambda s: not str(s).endswith(".mp3")


def generations():
    meta = pd.read_csv(M.DATA / "meta" / "sonics_selected.csv"); ai = meta[meta.split == "test"].groupby("algorithm").head(20)
    ai = [str(M.DATA / "sonics" / "test" / f) for f in ai.file]
    hu = [str(p) for p in sorted((M.DATA / "fma" / "test").glob("*.mp3"))[:40]] + M.songs("musdb")[:20]
    kinds = ("clean", "varispeed_+3pct", "varispeed_-4pct", "pitch_shift_+1st")
    jobs = [(True, f, k, False) for k in kinds for f in ai] + [(False, f, k, p) for k in kinds for p in (False, True) for f in hu]
    rows = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for is_ai, k, pre, fo, ce, m16 in ex.map(_gen_job, jobs, chunksize=4):
            rows.append(dict(ai=is_ai, kind=k, pre=pre, fourier_sonics=fo, cepstral_sonics=ce, spec_g5_mean=float(D.spec_scores("spec_g5", m16, "mps").mean())))
    d = pd.DataFrame(rows); out = []
    for k in kinds:
        a = d[d.ai & (d.kind == k)]
        for pre in (False, True):
            h = d[~d.ai & (d.kind == k) & (d.pre == pre)]
            for det in ("fourier_sonics", "cepstral_sonics", "spec_g5_mean"):
                out.append(dict(perturbation=k, human_generations=2 if pre else 1, detector=det, n_ai=len(a), n_human=len(h),
                                auc=roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(h))], np.r_[a[det], h[det]]), ai_recall=(a[det] > .5).mean(), human_fp=(h[det] > .5).mean(),
                                recall_at_5pct_fp=(a[det] > np.quantile(h[det], .95)).mean()))
    return pd.DataFrame(out)


def _ff(x, sr, codec, br, fmt):
    peak = max(1.0, float(np.abs(x).max()) / .98)
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-c:a", codec, "-b:a", br, "-f", fmt, "-"], input=(x / peak).astype(np.float32).tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-f", {"adts": "aac"}.get(fmt, fmt), "-i", "-", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-"], input=enc, capture_output=True, check=True).stdout
    return np.frombuffer(dec, np.float32) * peak


LOW = signal.butter(12, 10600, fs=24000, output="sos")
PLAIN = {"mp3_64k": lambda x: _ff(x, 24000, "libmp3lame", "64k", "mp3"), "opus_48k": lambda x: _ff(x, 24000, "libopus", "48k", "ogg"), "aac_64k": lambda x: _ff(x, 24000, "aac", "64k", "adts"),
         "resample_22k05": lambda x: soxr.resample(soxr.resample(x, 24000, 22050, quality="HQ"), 22050, 24000, quality="HQ")}


NEURAL = ("encodec_24k", "vocos_encodec_24k", "vocos_mel_24k")
FMAX = 10500                                                       # below the cut-offs of the plain codecs and of a 22.05 kHz resample


def _codec_job(path):
    import soundfile as sf, bench_vocoders as V
    home = M.DATA / "stage_a_vocoders"; x = sf.read(home / "human_24k" / path, dtype="float32")[0]; r = {}
    ys = {"human": x, **{k: M.normalise(f(x).copy()) for k, f in PLAIN.items()}, **{k: sf.read(home / k / path, dtype="float32")[0] for k in NEURAL}}
    for k, y in ys.items():
        y = signal.sosfiltfilt(LOW, y).astype(np.float32)          # same upper edge for every version, so an edge cannot give one away
        r[k] = (D.fingerprint(y, 24000, V.FMIN, FMAX)[0], V.phase_and_modulation_features(y))
    return r


def codecs():
    """The fitted magnitude and phase tests of bench_vocoders.py. Fit human against one neural vocoder, then show the held-out fold human audio that met no
    network at all, only MP3, Opus, AAC or a resampler. Threshold: 5% of untouched human songs flagged. Needs src/vocoder_audio.py first."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    names = sorted(p.name for p in (M.DATA / "stage_a_vocoders" / "human_24k").glob("*.wav"))
    with ProcessPoolExecutor(WORKERS) as ex: R = list(ex.map(_codec_job, names, chunksize=4))
    n = len(R); g, out = np.arange(n), []
    for i, feat, mk in ((0, "magnitude", lambda: LogisticRegression(C=.5, max_iter=1000)), (1, "phase", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=1000)))):
        F = {k: np.stack([q[k][i] for q in R]) for k in R[0]}
        for target in NEURAL + tuple(PLAIN):
            s = {k: np.zeros(n) for k in F}
            for tr, te in GroupKFold(5).split(g, groups=g):
                m = mk().fit(np.r_[F["human"][tr], F[target][tr]], np.r_[np.zeros(len(tr)), np.ones(len(tr))])
                for k in F: s[k][te] = m.decision_function(F[k][te])
            t = np.quantile(s["human"], .95); out.append(dict(features=feat, fitted_on=target, auc=roc_auc_score(np.r_[np.zeros(n), np.ones(n)], np.r_[s["human"], s[target]]), **{f"flags_{k}": (s[k] > t).mean() for k in F if k != "human"}))
    return pd.DataFrame(out)


def _win_job(a):
    cond, x = a; c = np.arange(0, 117, 2.0)
    fp = np.stack([D.fingerprint(x[int(t * M.SR): int((t + 4) * M.SR)], *D.BANDS["fourier_codec"])[0] for t in c])
    inside = (np.minimum(c + 4, 75) - np.maximum(c, 45)) / 4 >= .5
    return cond, inside, C.cepstral_score_fp("cepstral_codec_sw4", fp)[0], np.array([D.fourier_score("fourier_codec", f) for f in fp])


def ceiling():
    import build as B
    n = len(M.medley_plan()); s0, s1 = 45 * M.SR, 75 * M.SR; items = []
    for j, song in enumerate(M.songs()[:24]):
        items += [("whole mix", M.mix(song, "conv_crunch", j % n, 0)), ("bare guitar", M.medley("conv_crunch", j % n))]
    coded = B.roundtrip("encodec", [x[s0:s1] for _, x in items]); jobs = []
    for (c, x), y in zip(items, coded):
        z = x.copy(); z[s0:s1] = y[: s1 - s0]; jobs.append((c, z))
    rows = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for c, ins, ce, fo in ex.map(_win_job, jobs):
            for det, p in (("cepstral_codec_sw4", ce), ("fourier_codec", fo)): rows.append(dict(insert=c, detector=det, auc=roc_auc_score(ins, p), inside=(p[ins] > .5).mean(), outside=(p[~ins] > .5).mean()))
    return pd.DataFrame(rows).groupby(["insert", "detector"]).agg(n_songs=("auc", "size"), mean_auc=("auc", "mean"), median_auc=("auc", "median"), flagged_inside=("inside", "mean"), flagged_outside=("outside", "mean")).reset_index()


WOBBLE = {"as calibrated": (.0045, .55, .0015, 5.3), "slower, deeper": (.007, .3, .001, 4.0), "faster": (.003, 1.2, .002, 9.0)}


def _wobble_job(a):
    import score as SC
    is_ai, src, kind = a; d1, f1, d2, f2 = WOBBLE[kind]; x = M.backing(src)[:30 * M.SR] if kind_is_song(src) else SC.load_song(src, 30)[0]
    u = soxr.resample(x, M.SR, 4 * M.SR, quality="HQ"); t = np.arange(len(u)) / (4 * M.SR); i = np.cumsum(1 + d1 * np.sin(2 * np.pi * f1 * t) + d2 * np.sin(2 * np.pi * f2 * t)) - 1
    i = i[(i >= 0) & (i < len(u) - 1)]; y = M.normalise(soxr.resample(np.interp(i, np.arange(len(u)), u).astype(np.float32), 4 * M.SR, M.SR, quality="HQ"))
    return is_ai, kind, C.viterbi_score("viterbi_sonics", D.to_sonics_format(y)[0], 16000)


def wobble():
    meta = pd.read_csv(M.DATA / "meta" / "sonics_selected.csv"); ai = [str(M.DATA / "sonics" / "test" / f) for f in meta[meta.split == "test"].groupby("algorithm").head(20).file]
    hu = [str(p) for p in sorted((M.DATA / "fma" / "test").glob("*.mp3"))[:40]] + M.songs("musdb")[:20]
    with ProcessPoolExecutor(WORKERS) as ex: d = pd.DataFrame(ex.map(_wobble_job, [(a, f, k) for k in WOBBLE for a, fs in ((True, ai), (False, hu)) for f in fs], chunksize=4), columns=["ai", "wobble", "p"])
    return pd.DataFrame([dict(wobble=k, n_ai=int(g.ai.sum()), n_human=int((~g.ai).sum()), auc=roc_auc_score(g.ai, g.p), ai_recall=(g.p[g.ai] > .5).mean(), human_fp=(g.p[~g.ai] > .5).mean(), recall_at_5pct_fp=(g.p[g.ai] > g.p[~g.ai].quantile(.95)).mean()) for k, g in d.groupby("wobble", sort=False)])


if __name__ == "__main__":
    t = time.time(); part = sys.argv[1]; r = {"generations": generations, "codecs": codecs, "ceiling": ceiling, "wobble": wobble}[part]()
    r.to_csv(OUT / f"check_stage_a_{part}.csv", index=False); print(r.to_string(index=False, float_format="%.3f")); print(f"{part} DONE {time.time() - t:.0f}s")
