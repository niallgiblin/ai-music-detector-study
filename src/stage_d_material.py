"""Stage D material builder (STAGE_D_PROTOCOL.md):
1. pull_modern : Download modern commercial generator tracks (Suno v4.5, Suno v5, Suno v5.5, modern high-bitrate Udio).
2. pitch       : Render Praat TD-PSOLA vocal pitch correction (melodyne_natural & autotune_hard) on 49 MUSDB 30 s singing excerpts.
3. master      : Render automated mastering (matchering_human, matchering_suno, ott_loud) on all 135 full-length MUSDB 120 s songs.

Usage:
    .venv/bin/python src/stage_d_material.py pull_modern
    .venv/bin/python src/stage_d_material.py pitch
    .venv/bin/python src/stage_d_material.py master
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import csv, io, json, pathlib, random, shutil, sys, tarfile, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, requests, soundfile as sf
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import material as M, stage_b_material as SBM
from whyflagged import diagnostics as WF

D_DIR = M.DATA / "stage_d"
MOD_DIR = D_DIR / "modern_gen"
PITCH_DIR = D_DIR / "pitch"
MASTER_DIR = D_DIR / "master"
META_MOD = M.DATA / "meta" / "stage_d_modern_selected.csv"
SEED_D = 20261223
WORKERS = int(os.environ.get("WORKERS", 4))


# ==============================================================================
# 1. Modern commercial AI generators (Suno v4.5, v5, v5.5, Udio)
# ==============================================================================
def _audio_info(path: pathlib.Path):
    x, sr, fmt = WF.load(path)
    return sr, x.shape[1], round(x.shape[0] / sr, 2), fmt


def pull_modern():
    from huggingface_hub import hf_hub_download, hf_hub_url

    for sub in ("suno_v4_5", "suno_v5", "suno_v5_5", "udio_modern"):
        (MOD_DIR / sub).mkdir(parents=True, exist_ok=True)
    META_MOD.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED_D)
    rows = []

    # --- A. robertbschuette/suno-ai-music-dataset (CC-BY-4.0): Suno v5 (n=40), Suno v5.5 (n=40), plus 10 Suno v4.5 ---
    meta_p = hf_hub_download("robertbschuette/suno-ai-music-dataset", "metadata.csv", repo_type="dataset")
    df_r = pd.read_csv(meta_p)
    df_r = df_r[df_r["status"].fillna("complete") == "complete"].copy()

    def sample_robert(cond, ver_filter, min_dur, k_take):
        sub = df_r[ver_filter(df_r) & (df_r["duration"] >= min_dur)].sort_values("id")
        picks = list(sub.to_dict("records"))
        rng.shuffle(picks)
        picks = picks[:k_take]
        out = []
        for idx, rec in enumerate(picks, start=1):
            fname = str(rec["file_name"])
            tid = str(rec["id"])
            dst = MOD_DIR / cond / f"{cond}_{idx:02d}_{tid[:8]}.mp3"
            if not dst.exists() or dst.stat().st_size < 10000:
                src = hf_hub_download("robertbschuette/suno-ai-music-dataset", fname, repo_type="dataset")
                shutil.copyfile(src, dst)
            sr, ch, sec, fmt = _audio_info(dst)
            out.append(dict(
                cond=cond, item=dst.stem, source_repo="robertbschuette/suno-ai-music-dataset",
                track_id=tid, model_version=rec["major_model_version"], model_name=rec["model_name"],
                sr=sr, channels=ch, seconds=sec, kbps=round(dst.stat().st_size * 8 / max(sec, 1e-3) / 1000, 1),
                title=str(rec.get("title", ""))[:80],
            ))
        print(f"[pull_modern] {cond} from robertbschuette: {len(out)} tracks ready", flush=True)
        return out

    rows.extend(sample_robert("suno_v5", lambda d: (d["major_model_version"] == "v5") & (d["model_name"] == "chirp-crow"), 120.0, 40))
    rows.extend(sample_robert("suno_v5_5", lambda d: (d["major_model_version"] == "v5.5") & (d["model_name"] == "chirp-fenix"), 120.0, 40))

    v45_robert = sample_robert("suno_v4_5", lambda d: d["model_name"] == "chirp-auk", 120.0, 10)
    rows.extend(v45_robert)
    seen_ids = {r["track_id"] for r in v45_robert}

    # --- B. webshart/suno-various-94k (exact HTTP Range byte pulls from shard 00000) to reach n=40 for suno_v4_5 ---
    need_v45 = 40 - len(v45_robert)
    if need_v45 > 0:
        idx_p = hf_hub_download("webshart/suno-various-94k", "original/suno-various-94k-00000.json", repo_type="dataset")
        shard_info = json.loads(pathlib.Path(idx_p).read_text(encoding="utf-8"))
        tar_url = hf_hub_url("webshart/suno-various-94k", f"original/{shard_info['path']}", repo_type="dataset")
        cands = []
        for k, entry in sorted(shard_info["files"].items()):
            jm = entry.get("json_metadata") or {}
            tid = str(jm.get("id", pathlib.Path(k).stem))
            if tid in seen_ids:
                continue
            if jm.get("model_name") == "chirp-auk" and float(jm.get("duration", 0)) >= 120.0:
                cands.append((tid, entry, jm))
        rng.shuffle(cands)
        sess = requests.Session()
        got = 0
        for tid, entry, jm in cands:
            if got >= need_v45:
                break
            idx = len(v45_robert) + got + 1
            dst = MOD_DIR / "suno_v4_5" / f"suno_v4_5_{idx:02d}_{tid[:8]}.mp3"
            if not dst.exists() or dst.stat().st_size != int(entry["length"]):
                off, length = int(entry["offset"]), int(entry["length"])
                resp = sess.get(tar_url, headers={"Range": f"bytes={off}-{off + length - 1}"}, timeout=60)
                if resp.status_code not in (200, 206) or len(resp.content) != length:
                    print(f"Warning: HTTP {resp.status_code} (len {len(resp.content)} vs {length}) for {tid}, trying next", flush=True)
                    continue
                dst.write_bytes(resp.content)
            try:
                sr, ch, sec, _ = _audio_info(dst)
            except Exception as e:
                print(f"Skipping unreadable Range MP3 {tid}: {e}", flush=True)
                dst.unlink(missing_ok=True)
                continue
            if sec < 60.0:
                dst.unlink(missing_ok=True)
                continue
            got += 1
            rows.append(dict(
                cond="suno_v4_5", item=dst.stem, source_repo="webshart/suno-various-94k",
                track_id=tid, model_version=str(jm.get("major_model_version", "v4.5-all")), model_name="chirp-auk",
                sr=sr, channels=ch, seconds=sec, kbps=round(dst.stat().st_size * 8 / max(sec, 1e-3) / 1000, 1),
                title=str(jm.get("title", ""))[:80],
            ))
        print(f"[pull_modern] suno_v4_5 total: {len(v45_robert) + got} tracks ready", flush=True)

    # --- C. blanchon/udio_dataset (streamed tar extraction, first 40 valid stereo tracks >= 60 s) ---
    existing_udio = sorted((MOD_DIR / "udio_modern").glob("udio_modern_*.mp3"))
    udio_rows = []
    if len(existing_udio) >= 40:
        for dst in existing_udio[:40]:
            sr, ch, sec, _ = _audio_info(dst)
            udio_rows.append(dict(
                cond="udio_modern", item=dst.stem, source_repo="blanchon/udio_dataset",
                track_id=dst.stem.split("_")[-1], model_version="udio", model_name="udio-stereo",
                sr=sr, channels=ch, seconds=sec, kbps=round(dst.stat().st_size * 8 / max(sec, 1e-3) / 1000, 1),
                title=dst.stem,
            ))
    else:
        for p in existing_udio:
            p.unlink(missing_ok=True)
        got = 0
        for shard_idx in range(4):
            if got >= 40:
                break
            u_url = hf_hub_url("blanchon/udio_dataset", f"data/{shard_idx:04d}.tar", repo_type="dataset")
            print(f"[pull_modern] Streaming Udio from {u_url}...", flush=True)
            with requests.get(u_url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with tarfile.open(fileobj=resp.raw, mode="r|*") as tf:
                    for member in tf:
                        if not member.isfile() or not member.name.lower().endswith(".mp3"):
                            continue
                        if member.size < 1_200_000:  # skip tiny fragments (< ~50 s at high bitrate)
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        data = fobj.read()
                        tid = pathlib.Path(member.name).stem
                        dst = MOD_DIR / "udio_modern" / f"udio_modern_{got + 1:02d}_{tid}.mp3"
                        dst.write_bytes(data)
                        try:
                            sr, ch, sec, _ = _audio_info(dst)
                        except Exception:
                            dst.unlink(missing_ok=True)
                            continue
                        if sec < 60.0:
                            dst.unlink(missing_ok=True)
                            continue
                        got += 1
                        udio_rows.append(dict(
                            cond="udio_modern", item=dst.stem, source_repo="blanchon/udio_dataset",
                            track_id=tid, model_version="udio", model_name="udio-stereo",
                            sr=sr, channels=ch, seconds=sec, kbps=round(len(data) * 8 / max(sec, 1e-3) / 1000, 1),
                            title=tid,
                        ))
                        if got % 10 == 0:
                            print(f"[pull_modern] udio_modern {got}/40 ({sr} Hz, {ch}ch, {sec:.1f}s)", flush=True)
                        if got >= 40:
                            break
    rows.extend(udio_rows)
    pd.DataFrame(rows).to_csv(META_MOD, index=False)
    print(f"[pull_modern] DONE — wrote {len(rows)} rows to {META_MOD}", flush=True)


# ==============================================================================
# 2. Vocal pitch correction via Praat TD-PSOLA (melodyne_natural & autotune_hard)
# ==============================================================================
def tune_psola(v: np.ndarray, sr: int, mode: str) -> np.ndarray:
    """TD-PSOLA pitch correction using Praat (parselmouth).
    mode='autotune_hard'    : 0 ms hard chromatic snap (0% vibrato).
    mode='melodyne_natural' : note medians pulled 70% toward 12-TET, retaining 65% of intra-note vibrato/glides.
    """
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(v.astype(np.float64), sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", 0.01, 75.0, 600.0)
    pt = call(manip, "Extract pitch tier")
    n_pts = int(call(pt, "Get number of points"))
    if n_pts == 0:
        return v.astype(np.float32).copy()

    times = np.array([call(pt, "Get time from index", i) for i in range(1, n_pts + 1)], dtype=np.float64)
    freqs = np.array([call(pt, "Get value at index", i) for i in range(1, n_pts + 1)], dtype=np.float64)
    midi = 69.0 + 12.0 * np.log2(np.clip(freqs, 20.0, 5000.0) / 440.0)

    if mode == "autotune_hard":
        new_midi = np.round(midi)
    elif mode == "melodyne_natural":
        new_midi = np.empty_like(midi)
        start = 0
        for i in range(1, n_pts + 1):
            split = (i == n_pts)
            if not split:
                dt = times[i] - times[i - 1]
                cur_med = float(np.median(midi[start:i]))
                split = (dt > 0.05) or (abs(midi[i] - cur_med) > 0.8)
            if split:
                seg = midi[start:i]
                med = float(np.median(seg))
                center = med + 0.70 * (np.round(med) - med)
                new_midi[start:i] = center + 0.65 * (seg - med)
                start = i
    else:
        raise ValueError(f"Unknown pitch mode: {mode}")

    new_freqs = 440.0 * (2.0 ** ((new_midi - 69.0) / 12.0))
    new_pt = call("Create PitchTier", "tuned", snd.xmin, snd.xmax)
    for t_i, f_i in zip(times, new_freqs):
        call(new_pt, "Add point", float(t_i), float(f_i))
    call([new_pt, manip], "Replace pitch tier")
    resynth = call(manip, "Get resynthesis (overlap-add)")
    y = resynth.values[0].astype(np.float32)
    if len(y) < len(v):
        y = np.pad(y, (0, len(v) - len(y)))
    return y[: len(v)]


def _pitch_worker(song: str):
    src = SBM.B / "voice" / song / "vocals.wav"
    v, sr = sf.read(src, dtype="float32")
    out_dir = PITCH_DIR / song
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("melodyne_natural", "autotune_hard"):
        dst = out_dir / f"{mode}.wav"
        if dst.exists() and sf.info(dst).frames == len(v):
            continue
        y = tune_psola(v, sr, mode)
        sf.write(dst, y, sr, subtype="FLOAT")
    return song


def build_pitch():
    songs = M.songs("musdb")
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        done = list(ex.map(_pitch_worker, songs))
    print(f"[pitch] DONE — rendered melodyne_natural & autotune_hard for {len(done)} songs in {time.time() - t0:.1f}s", flush=True)


# ==============================================================================
# 3. Automated mastering (matchering_human, matchering_suno, ott_loud)
# ==============================================================================
def ott_loud_master(x: np.ndarray, sr: int = M.SR) -> np.ndarray:
    """3-band Linkwitz-Riley (250 Hz, 2500 Hz) upward + downward OTT compression
    followed by soft tanh saturation into a -8.0 LUFS / -0.3 dBFS brickwall ceiling,
    then re-normalised to the study's -14.0 LUFS / -1.0 dBFS scoring standard."""
    x64 = np.asarray(x, dtype=np.float64)
    sos_lo = signal.butter(2, 250.0, btype="low", fs=sr, output="sos")
    sos_mid = signal.butter(2, 2500.0, btype="low", fs=sr, output="sos")
    sos_env = signal.butter(1, 15.0, btype="low", fs=sr, output="sos")

    low = signal.sosfiltfilt(sos_lo, x64)
    rest = x64 - low
    mid = signal.sosfiltfilt(sos_mid, rest)
    high = rest - mid

    specs = (
        (low, -16.0, -34.0, 4.0, 2.5, 8.0, 1.5),
        (mid, -18.0, -36.0, 4.0, 2.5, 9.0, 1.5),
        (high, -22.0, -42.0, 4.0, 3.0, 12.0, 3.0),
    )
    summed = np.zeros_like(x64)
    for band, t_dn, t_up, r_dn, r_up, cap_up, makeup in specs:
        pwr = np.maximum(signal.sosfiltfilt(sos_env, band * band), 1e-12)
        env_db = 10.0 * np.log10(pwr)
        g_db = np.full_like(env_db, makeup)
        over = env_db > t_dn
        under = env_db < t_up
        g_db[over] -= (1.0 - 1.0 / r_dn) * (env_db[over] - t_dn)
        g_db[under] += np.minimum(cap_up, (1.0 - 1.0 / r_up) * (t_up - env_db[under]))
        summed += band * (10.0 ** (g_db / 20.0))

    y = summed.astype(np.float32)
    lkfs = M.loudness(y)
    drive = 10.0 ** ((-8.0 - lkfs) / 20.0) if np.isfinite(lkfs) else 2.0
    ceil = float(10.0 ** (-0.3 / 20.0))
    y_loud = np.clip(ceil * np.tanh((y * drive) / ceil), -ceil, ceil).astype(np.float32)
    return M.normalise(y_loud)


def _master_worker(args):
    song, ref_human_wav, ref_suno_wav = args
    import matchering as mg

    need = [c for c in ("matchering_human", "matchering_suno", "ott_loud")
            if not (MASTER_DIR / c / f"{song}.wav").exists()]
    if not need:
        return song

    x = M.backing(song)  # 120 s mono human mix at -14 LUFS
    if "ott_loud" in need:
        y_ott = ott_loud_master(x, M.SR)
        sf.write(MASTER_DIR / "ott_loud" / f"{song}.wav", y_ott, M.SR, subtype="PCM_24")

    mg_needs = [(c, ref_human_wav if c == "matchering_human" else ref_suno_wav)
                for c in ("matchering_human", "matchering_suno") if c in need]
    if mg_needs:
        with tempfile.TemporaryDirectory() as td:
            t_wav = f"{td}/target.wav"
            sf.write(t_wav, np.column_stack([x, x]), M.SR, subtype="PCM_24")
            for cond, ref_wav in mg_needs:
                o_wav = f"{td}/{cond}.wav"
                mg.process(target=t_wav, reference=ref_wav, results=[mg.pcm24(o_wav)])
                y, _ = sf.read(o_wav, dtype="float32")
                ym = y.mean(1)[: len(x)]
                if len(ym) < len(x):
                    ym = np.pad(ym, (0, len(x) - len(ym)))
                sf.write(MASTER_DIR / cond / f"{song}.wav", M.normalise(ym), M.SR, subtype="PCM_24")
    return song


def build_master():
    import score as SC

    for c in ("matchering_human", "matchering_suno", "ott_loud"):
        (MASTER_DIR / c).mkdir(parents=True, exist_ok=True)

    fma_files = sorted((M.DATA / "fma/test").glob("*.mp3"))
    suno_files = sorted((MOD_DIR / "suno_v5_5").glob("*.mp3"))
    if not fma_files or not suno_files:
        raise RuntimeError("Missing FMA reference or suno_v5_5 reference (run pull_modern first).")

    ref_dir = MASTER_DIR / "_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_human_wav = str(ref_dir / "ref_human_fma.wav")
    ref_suno_wav = str(ref_dir / "ref_suno_v5_5.wav")

    rh = SC.load_song(str(fma_files[0]), 120)[0]
    rs = SC.load_song(str(suno_files[0]), 120)[0]
    sf.write(ref_human_wav, np.column_stack([rh, rh]), M.SR, subtype="PCM_24")
    sf.write(ref_suno_wav, np.column_stack([rs, rs]), M.SR, subtype="PCM_24")
    print(f"[master] References: human={fma_files[0].name}, suno={suno_files[0].name}", flush=True)

    all_songs = M.songs("musdb") + M.songs("musdb_train")
    t0 = time.time()
    jobs = [(g, ref_human_wav, ref_suno_wav) for g in all_songs]
    with ProcessPoolExecutor(WORKERS) as ex:
        for idx, _ in enumerate(ex.map(_master_worker, jobs), start=1):
            if idx % 25 == 0 or idx == len(all_songs):
                print(f"[master] {idx}/{len(all_songs)} songs mastered ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pull_modern":
        pull_modern()
    elif cmd == "pitch":
        build_pitch()
    elif cmd == "master":
        build_master()
    else:
        sys.exit(f"Unknown command: {cmd}")
