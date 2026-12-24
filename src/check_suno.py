"""Two questions about Stage D's Suno result, added 24 Dec 2026.

1. Format or generation? SpecTTTra misses Suno v4.5-v5.5. Stage D compared those 48 kHz stereo MP3s with the older versions only in the SONICS format (16 kHz mono MP3).
   `old`: 80 Suno v3, v3.5 and v4 songs from the source and in the format of Stage D's v4.5 set, scored the same way.
2. Is WhyFlagged's comb in Suno songs caused by the format? `human48`: 135 human MUSDB songs saved as 48 kHz stereo MP3 at 192 kbps.
`fresh`: 90 more v4.5, v5 and v5.5 songs, none of them in Stage D. They test WhyFlagged's Suno label (src/check_whyflagged.py) and played no part in choosing its rule.

    .venv/bin/python src/check_suno.py pull          old and fresh songs from webshart/suno-various-94k -> data/stage_d/suno_check
    .venv/bin/python src/check_suno.py old|human48   writes results/stage_d/check_suno_<name>.csv
    .venv/bin/python src/check_suno.py summary       writes results/stage_d_check_suno.csv
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import json, pathlib, random, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np, pandas as pd, soundfile as sf, soxr
import material as M, detectors as D, stage_d_material as SD, stage_d_score as Q
from whyflagged import diagnostics as WF

REPO, DIR, OUT = "webshart/suno-various-94k", SD.D_DIR / "suno_check", M.ROOT / "results/stage_d"
OLD, FRESH, DETECTORS = {"v3": 10, "v3.5": 40, "v4": 33}, {"v4.5-all": 30, "v5": 30, "v5.5": 30}, ("spec_a5_mean", "spec_g5_mean", "spec_a120", "spec_g120", "fourier_sonics", "lofcz")
files = lambda kind: sorted((DIR / kind).glob("*.mp3"))


def pull():
    import requests; from huggingface_hub import hf_hub_download, hf_hub_url
    s = json.loads(pathlib.Path(hf_hub_download(REPO, "original/suno-various-94k-00000.json", repo_type="dataset")).read_text()); url = hf_hub_url(REPO, f"original/{s['path']}", repo_type="dataset"); used = {str(t) for t in pd.read_csv(SD.META_MOD).track_id}; jobs = []
    for kind, want in (("old", OLD), ("fresh", FRESH)):
        (DIR / kind).mkdir(parents=True, exist_ok=True)
        for version, n in want.items():
            c = sorted((k, e) for k, e in s["files"].items() if (m := e.get("json_metadata") or {}).get("major_model_version") == version and float(m.get("duration") or 0) >= 120 and str(m.get("id")) not in used)
            random.Random(20261224).shuffle(c); jobs += [(kind, version, k, e) for k, e in c[:n]]

    def get(j):
        kind, version, k, e = j; p = DIR / kind / f"{version}__{pathlib.Path(k).stem[:12]}.mp3"; o, n = int(e["offset"]), int(e["length"])
        if p.exists() and p.stat().st_size == n: return True
        r = requests.get(url, headers={"Range": f"bytes={o}-{o + n - 1}"}, timeout=90)
        if len(r.content) == n: p.write_bytes(r.content)
        return len(r.content) == n
    with ThreadPoolExecutor(6) as ex: print(sum(ex.map(get, jobs)), "of", len(jobs), "songs here")


def old():
    J = [("suno_old", dict(cond=p.name.split("__")[0], item=p.stem), ("file", str(p), 120)) for p in files("old")]
    with Pool(int(os.environ.get("WORKERS", 4))) as p: d = pd.DataFrame([r for r, _ in p.map(Q.cpu_worker, J, 1)])
    rows = []
    for w, info, j in J:
        r = dict(info); x = {"": np.load(Q.key(w, info))["m16"].astype(np.float32) / 16384, "_nomp3": soxr.resample(Q.build(j)[0], M.SR, 16000, quality="VHQ")}
        for tag, y in x.items():
            for n in ("spec_a5", "spec_g5"): r[n + tag + "_mean"] = float(D.spec_scores(n, Q.loop(y, 80000), "mps").mean())
            for n in ("spec_a120", "spec_g120"): r[n + tag] = float(D.spec_scores(n, Q.loop(y, 1920000), "mps")[0])
        rows.append(r)
    d.merge(pd.DataFrame(rows), on=["cond", "item"]).to_csv(OUT / "check_suno_old.csv", index=False)


def as_mp3(g):
    x = soxr.resample(M.backing(g), M.SR, 48000, quality="VHQ")
    with tempfile.TemporaryDirectory() as t:
        sf.write(f"{t}/a.wav", np.column_stack([x, x]), 48000, subtype="PCM_24"); subprocess.run(["ffmpeg", "-v", "error", "-i", f"{t}/a.wav", "-c:a", "libmp3lame", "-b:a", "192k", f"{t}/a.mp3"], check=True); return WF.load(f"{t}/a.mp3")[:2]


def human(g): c = WF.measure(*as_mp3(g))["comb"]; return dict(song=g, label=c["label"], spacing_hz=c["spacing_hz"], z_decoder=c["z_decoder"])


def human48():
    with Pool(int(os.environ.get("WORKERS", 4))) as p: pd.DataFrame(p.map(human, M.songs("musdb") + M.songs("musdb_train"), 2)).to_csv(OUT / "check_suno_human48.csv", index=False)


def summary():
    from statsmodels.stats.proportion import proportion_confint
    d = pd.read_csv(OUT / "check_suno_old.csv"); new = pd.read_csv(OUT / "modern_gen_cpu.csv").merge(pd.read_csv(OUT / "modern_gen_spec.csv"), on=["cond", "item"]); new = new[new.cond.str.startswith("suno")]; rows = []
    for where, t in (("check", d), ("stage_d", new)):
        for v, g in t.groupby("cond"):
            for n in DETECTORS:
                k = int((g[n] >= .5).sum()); lo, hi = proportion_confint(k, len(g), method="wilson"); rows.append(dict(source=where, version=v.replace("suno_", "").replace("_", "."), detector=n, n=len(g), flagged=k, rate=k / len(g), lo=lo, hi=hi))
    r = pd.DataFrame(rows); r.to_csv(M.ROOT / "results/stage_d_check_suno.csv", index=False); print(r.pivot(index="detector", columns="version", values="rate").round(2).to_string()); print("human songs as 48 kHz MP3:", pd.read_csv(OUT / "check_suno_human48.csv").label.value_counts().to_dict())


if __name__ == "__main__": t = time.time(); dict(pull=pull, old=old, human48=human48, summary=summary)[sys.argv[1]](); print(f"{time.time() - t:.0f}s")
