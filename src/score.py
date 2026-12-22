"""Score audio with every detector. Workers decode and build features (1 thread each); the GPU runs SpecTTTra.

    python src/score.py controls|controls30|train|clips|medleys|mixes|mixes_ext|demucs|gen   (add _raw to skip the MP3 step)
Writes results/scores_<set>.csv (one row per item) and data/fp/<set>.npz (Fourier fingerprints).
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, pickle
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import detectors as D, material as M

ROOT = M.ROOT; WORKERS = int(os.environ.get("WORKERS", 3))


def load_song(path, seconds=120):
    import librosa
    x, _ = librosa.load(path, sr=M.SR, mono=True)
    n = seconds * M.SR; i = max(0, int((len(x) - n) / 4 * 3))       # same crop rule as the SONICS test code
    x = x[i: i + n]
    return M.normalise(x), len(x) / M.SR


def make(job):
    kind, a = job[0], job[1:]
    try:
        if kind == "song": x = load_song(a[0])[0]
        elif kind == "excerpt": x = load_song(a[0], 30)[0]
        elif kind == "wav": x = M.normalise(__import__("soundfile").read(a[0], dtype="float32")[0])
        elif kind == "backing": x = M.backing(a[0])
        elif kind == "clip": x = M.clip(*a)
        elif kind == "medley": x = M.medley(*a)
        elif kind == "mix": x = M.mix(*a)
        x16 = D.soxr.resample(x, M.SR, 16000, quality="VHQ"); m16, br = D.to_sonics_format(x)
        fps = {"fourier_codec": D.fingerprint(x, *D.BANDS["fourier_codec"])[0],
               "fourier_sonics": D.fingerprint(m16, *D.BANDS["fourier_sonics"])[0],
               "fourier_sonics_nomp3": D.fingerprint(x16, *D.BANDS["fourier_sonics"])[0]}
        return dict(m16=m16.astype(np.float32), x16=x16, fps=fps, kbps=br / 1000, seconds=len(x) / M.SR)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}")


def jobs_for(which):
    which = which.removesuffix("_raw")                              # *_raw: same audio, 16 kHz but no MP3 step
    meta = pd.read_csv(M.DATA / "meta" / "sonics_selected.csv").set_index("file")
    if which in ("controls", "controls30", "train"):
        s = "train" if which == "train" else "test"
        for kind, sec in (("song", 120), ("excerpt", 30)):          # fit on both lengths; test each length separately
            if (which, sec) in (("controls", 30), ("controls30", 120)): continue
            for f in sorted((M.DATA / "sonics" / s).glob("*.mp3")):
                yield (kind, str(f)), dict(set="ai_sonics", item=f.stem, algorithm=meta.algorithm.get(f.name), split=s, level=sec)
            for f in sorted((M.DATA / "fma" / s).glob("*.mp3")):
                yield (kind, str(f)), dict(set="human_fma", item=f.stem, split=s, level=sec)
        if which == "controls":
            for g in M.songs(): yield ("backing", g), dict(set="human_musdb", item=g, split="test")
    elif which == "clips":
        for c in M.CONDS:
            for f in sorted((M.DATA / "final" / c).glob("*.wav"), key=lambda p: int(p.stem)): yield ("clip", c, int(f.stem)), dict(cond=c, item=int(f.stem))
    elif which == "medleys":
        for c in M.CONDS:
            if (M.DATA / "final" / c).exists():
                for k in range(len(M.medley_plan())): yield ("medley", c, k), dict(cond=c, item=k)
    elif which == "gen":
        for d in sorted((M.DATA / "final_gen").iterdir()):
            for f in sorted(d.glob("*.wav")): yield ("wav", str(f)), dict(cond=d.name, item=int(f.stem))
    elif which == "demucs":
        valid = set(M.songs())
        for d in sorted((M.DATA / "final_demucs").iterdir()):
            if d.is_dir() and d.name in valid:
                for f in sorted(d.glob("*.wav")): yield ("wav", str(f)), dict(cond=f.stem, item=d.name)
    elif which in ("mixes", "mixes_ext"):
        n = len(M.medley_plan())
        for j, g in enumerate(M.songs()) if which == "mixes" else enumerate(M.songs("musdb_train"), 50):
            for lv in (0, -6):
                for c in M.CONDS:
                    if c != "di": yield ("mix", g, c, j % n, lv), dict(cond=c, item=g, medley=j % n, level=lv)


def bounded(ex, jobs, depth):
    """Like ex.map, but with only `depth` jobs in flight, so finished audio cannot pile up in memory."""
    it, q = iter(jobs), deque()
    for j in it:
        q.append((j, ex.submit(make, j[0])))
        if len(q) >= depth: k, f = q.popleft(); yield k, f.result()
    while q: k, f = q.popleft(); yield k, f.result()


def tags(which, r):
    if which.endswith("_raw"): return [("_nomp3", r["x16"])]
    return [("", r["m16"]), ("_nomp3", r["x16"])]


def main(which):
    long = ["spec_a120", "spec_g120"]; short = ["spec_a5", "spec_g5"]
    use = {"controls": long + short, "train": [], "controls30": short, "clips": short, "medleys": long + short, "mixes": long + short, "mixes_ext": long + short, "demucs": long + short, "gen": short}[which.removesuffix("_raw")]
    part = M.DATA / "fp" / f"{which}.partial.pkl"; part.parent.mkdir(exist_ok=True)
    rows, fps = pickle.loads(part.read_bytes()) if part.exists() else ([], [])
    key = lambda d: tuple(str(d.get(k)) for k in ("set", "cond", "item", "level"))
    done = {key(r) for r in rows}
    jobs = [j for j in jobs_for(which) if key(j[1]) not in done]; total = len(jobs) + len(rows); t = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        for (job, info), r in bounded(ex, jobs, WORKERS + 2):
            if "error" in r: print("SKIP", info, r["error"], flush=True); continue
            row = dict(info, seconds=r["seconds"], kbps=r["kbps"])
            for d in use:
                for tag, x in tags(which, r):
                    p = D.spec_scores(d, x, "mps")
                    if d in long: row[d + tag] = float(p[0])
                    else: row[d + tag + "_mean"], row[d + tag + "_max"] = float(p.mean()), float(p.max())
            rows.append(row); fps.append(r["fps"])
            if len(rows) % 50 == 0:
                part.write_bytes(pickle.dumps((rows, fps))); print(f"{which} {len(rows)}/{total} {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / f"scores_{which}.csv", index=False)
    if which in ("controls30", "clips", "mixes"):
        raw_cols = [c for c in df.columns if c in ("set", "cond", "item", "algorithm", "split", "medley", "level", "seconds", "kbps") or "_nomp3" in c]
        df[raw_cols].to_csv(ROOT / "results" / f"scores_{which}_raw.csv", index=False)
    (M.DATA / "fp").mkdir(exist_ok=True)
    np.savez(M.DATA / "fp" / f"{which}.npz", **{k: np.stack([f[k] for f in fps]) for k in fps[0]})
    if which in ("controls30", "clips", "mixes"):
        np.savez(M.DATA / "fp" / f"{which}_raw.npz", **{k: np.stack([f[k] for f in fps]) for k in fps[0]})
    part.unlink(missing_ok=True)
    print(f"{which} DONE {len(df)} rows in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
