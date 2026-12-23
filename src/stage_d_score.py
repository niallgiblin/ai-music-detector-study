"""Score the Stage D sets (STAGE_D_PROTOCOL.md) across all 9 open detectors + frozen WhyFlagged diagnostics.

    .venv/bin/python src/stage_d_score.py cpu  master pitch modern_gen modern_gen30
    .venv/bin/python src/stage_d_score.py spec master pitch modern_gen modern_gen30
    .venv/bin/python src/stage_d_score.py ast  master pitch modern_gen modern_gen30

Writes results/stage_d/<set>_{cpu,spec,ast}.csv and data/fp/stage_d_<set>.npz.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import hashlib, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soundfile as sf, soxr

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import material as M, detectors as D, cepstral as C, stage_b_material as SBM, stage_b_score as SBS, stage_d_material as SDM
from whyflagged import diagnostics as WF

OUT = M.ROOT / "results" / "stage_d"
CACHE = SDM.D_DIR / "cache"
WORKERS = int(os.environ.get("WORKERS", 4))
SR = M.SR

rd = lambda p: sf.read(p, dtype="float32")[0]
loop = lambda x, n: np.tile(x, int(np.ceil(n / len(x))))[:n] if len(x) < n else x
key = lambda which, info: CACHE / which / (hashlib.md5(f"{info['cond']}|{info['item']}".encode()).hexdigest() + ".npz")


def jobs(which: str):
    if which == "master":
        for g in M.songs("musdb") + M.songs("musdb_train"):
            yield dict(cond="untouched", item=g), ("backing", g)
            for c in ("matchering_human", "matchering_suno", "ott_loud"):
                yield dict(cond=c, item=g), ("wav", str(SDM.MASTER_DIR / c / f"{g}.wav"))
    elif which == "pitch":
        for g in M.songs("musdb"):
            for c in ("true", "melodyne_natural", "autotune_hard"):
                for mix in (0, 1):
                    yield dict(cond=f"{c}_{'mix' if mix else 'vocal'}", item=g), ("pitch", g, c, mix)
    elif which in ("modern_gen", "modern_gen30"):
        sec = 120 if which == "modern_gen" else 30
        for c in ("suno_v4_5", "suno_v5", "suno_v5_5", "udio_modern"):
            for f in sorted((SDM.MOD_DIR / c).glob("*.mp3")):
                yield dict(cond=c, item=f.stem), ("file", str(f), sec)
        for f in sorted((SDM.MOD_DIR / "acestep_wav").glob("*.wav")):
            yield dict(cond="acestep_wav", item=f.stem), ("file", str(f), sec)
    else:
        raise ValueError(f"Unknown Stage D set: {which}")


def build(j):
    """Return (x44_norm_mono, wf_raw_2d, wf_sr, native_seconds)."""
    k, a = j[0], j[1:]
    if k == "backing":
        x = M.backing(a[0])
        return x, x[:, None], SR, len(x) / SR
    if k == "wav":
        x = M.normalise(rd(a[0]))
        return x, x[:, None], SR, len(x) / SR
    if k == "pitch":
        g, c, mix = a
        home_b = SBM.B / "voice" / g
        v = rd(home_b / "vocals.wav")
        w = v if c == "true" else SBM.rms_match(rd(SDM.PITCH_DIR / g / f"{c}.wav"), v)
        x = M.normalise(w + rd(home_b / "rest.wav")) if mix else M.normalise(w)
        return x, x[:, None], SR, len(x) / SR
    if k == "file":
        path, sec = a[0], int(a[1])
        raw, sr, _ = WF.load(path)
        native_sec = raw.shape[0] / sr
        mono = raw.mean(1).astype(np.float32)
        if sr != SR:
            mono = soxr.resample(mono, sr, SR, quality="VHQ")
        n = sec * SR
        if len(mono) >= n:
            i0 = max(0, int((len(mono) - n) / 4 * 3))  # same 3/4 placement rule as SONICS & score.py
            crop = mono[i0: i0 + n]
            j0 = max(0, int((raw.shape[0] - sec * sr) / 4 * 3))
            wf_raw = raw[j0: j0 + sec * sr]
        else:
            # For modern_gen (120 s) on shorter clips (e.g. 31 s ACE-Step), evaluate WhyFlagged on the unlooped native file so looping never creates artificial periodicity, and loop x only for fixed-window classifiers.
            crop = loop(mono, n)
            wf_raw = raw
        return M.normalise(crop), wf_raw, sr, native_sec
    raise ValueError(k)


def cpu_worker(task):
    which, info, j = task
    try:
        x, wf_raw, wf_sr, native_sec = build(j)
    except Exception as e:
        return dict(info, error=f"{type(e).__name__}: {e}"), None

    x16 = soxr.resample(x, SR, 16000, quality="VHQ")
    m16, _ = D.to_sonics_format(x)
    f44, _ = D.fingerprint(x, *D.BANDS["fourier_codec"])
    f16, _ = D.fingerprint(m16, *D.BANDS["fourier_sonics"])
    f16_raw, _ = D.fingerprint(x16, *D.BANDS["fourier_sonics"])

    # Frozen Stage C WhyFlagged diagnostics
    wfm = WF.measure(wf_raw, wf_sr)
    comb = wfm.get("comb") or {}
    cut = wfm.get("cutoff") or {}

    r = dict(
        info,
        seconds=round(len(x) / SR, 3),
        native_seconds=round(native_sec, 3),
        native_sr=int(wf_sr),
        fourier_codec=D.fourier_score("fourier_codec", f44),
        fourier_sonics=D.fourier_score("fourier_sonics", f16),
        fourier_sonics_nomp3=D.fourier_score("fourier_sonics", f16_raw),
        cepstral_codec=C.cepstral_score_fp("cepstral_codec", f44)[0],
        lofcz=SBS.lofcz(x16),
        lofcz_mp3=SBS.lofcz(m16),
        comb=comb.get("label", "unmeasured"),
        wf_decoder_comb=float(comb.get("label") in ("encodec_family", "upsampler_44k1")),
        comb_hz=float(comb.get("spacing_hz", 0.0)),
        comb_detail=comb.get("detail", ""),
        z_decoder=float(comb.get("z_decoder", 0.0)),
        z_hardware=float(comb.get("z_hardware", 0.0)),
        z_other=float(comb.get("z_other", 0.0)),
        cutoff_hz=float(cut["hz"]) if cut else np.nan,
        cutoff_drop_db=float(cut["drop_db"]) if cut else np.nan,
    )

    p = key(which, info)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = lambda y: np.clip(np.round(y * 16384), -32768, 32767).astype(np.int16)
    n60 = 60 * 16000
    x16_60 = loop(x16, n60)
    i0 = max(0, (len(x16_60) - n60) // 2)
    save_kw = dict(m16=q(m16), x60=q(x16_60[i0: i0 + n60]))
    if which in ("modern_gen", "modern_gen30"):
        save_kw["x16"] = q(x16)
    np.savez(p, **save_kw)
    return r, f44


def run_cpu(which: str):
    t0 = time.time()
    J = [(which, i, j) for i, j in jobs(which)]
    with ProcessPoolExecutor(WORKERS) as ex:
        R = list(ex.map(cpu_worker, J, chunksize=2))
    bad = [r for r, _ in R if "error" in r]
    ok = [(r, f) for r, f in R if "error" not in r]
    for b in bad[:5]:
        print("SKIP", b, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (M.DATA / "fp").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for r, _ in ok]).to_csv(OUT / f"{which}_cpu.csv", index=False)
    if ok:
        np.savez(M.DATA / "fp" / f"stage_d_{which}.npz", X=np.stack([f for _, f in ok]))
    print(f"[stage_d_score] {which} cpu DONE: {len(ok)} rows, {len(bad)} failed in {time.time() - t0:.0f}s", flush=True)


def run_spec(which: str):
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    dev = os.environ.get("DEV", "mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    rows = []
    also_nomp3 = which in ("modern_gen", "modern_gen30")
    for k, (info, _) in enumerate(jobs(which)):
        p = key(which, info)
        if not p.exists():
            continue
        z = np.load(p)
        m = z["m16"].astype(np.float32) / 16384.0
        r = dict(info)
        for n in ("spec_a5", "spec_g5"):
            r[n + "_mean"] = float(D.spec_scores(n, loop(m, 80000), dev).mean())
        for n in ("spec_a120", "spec_g120"):
            r[n] = float(D.spec_scores(n, loop(m, 1920000), dev)[0])
        if also_nomp3 and "x16" in z:
            x16 = z["x16"].astype(np.float32) / 16384.0
            for n in ("spec_a5", "spec_g5"):
                r[n + "_nomp3_mean"] = float(D.spec_scores(n, loop(x16, 80000), dev).mean())
            for n in ("spec_a120", "spec_g120"):
                r[n + "_nomp3"] = float(D.spec_scores(n, loop(x16, 1920000), dev)[0])
        rows.append(r)
        if (k + 1) % 100 == 0:
            print(f"[stage_d_score] {which} spec {k + 1} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{which}_spec.csv", index=False)
    print(f"[stage_d_score] {which} spec DONE: {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)


def run_ast(which: str):
    t0 = time.time()
    rows = []
    for info, _ in jobs(which):
        p = key(which, info)
        if not p.exists():
            continue
        x60 = np.load(p)["x60"].astype(np.float32) / 16384.0
        rows.append(dict(info, ast60=SBS.ast60(x60)))
        if len(rows) % 50 == 0:
            print(f"[stage_d_score] {which} ast {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{which}_ast.csv", index=False)
    print(f"[stage_d_score] {which} ast DONE: {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    fn = dict(cpu=run_cpu, spec=run_spec, ast=run_ast)[stage]
    for w in sys.argv[2:]:
        fn(w)
