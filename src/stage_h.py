"""Stage H (STAGE_H_PROTOCOL.md): is electronic music flagged more often than other human music?

    python src/stage_h.py pull           400 songs from the Free Music Archive -> data/stage_h/<set>/*.mp3, data/meta/stage_h_selected.csv
    python src/stage_h.py fast | ast     scores, with the code of src/stage_g.py -> results/stage_h/{fast,ast}.csv
    python src/stage_h.py summary        results/stage_h_{tests,genres}.csv
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import ast as literal, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import material as M, download as L, stage_g as G

DIR, OUT, META = M.DATA / "stage_h", M.ROOT / "results/stage_h", M.DATA / "meta/stage_h_selected.csv"; URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
GENRES = {"techno_house": {"Techno", "House", "Minimal Electronic", "Dance"}, "synth_pop": {"Synth Pop", "New Wave"}, "industrial_goth": {"Industrial", "Goth"}, "chip": {"Chip Music", "Chiptune"}, "breaks": {"Drum & Bass", "Dubstep", "Breakbeat", "Jungle", "Breakcore - Hard"}}
NOT_OTHER = set().union(*GENRES.values()) | {"Electronic", "Ambient Electronic", "IDM", "Glitch", "Downtempo", "Trip-Hop", "Chill-out", "Bigbeat", "Skweee", "Experimental", "Experimental Pop", "Noise", "Drone", "Ambient", "Electroacoustic", "Musique Concrete", "Sound Collage", "Audio Collage", "Field Recordings", "Sound Art", "Sound Poetry", "Avant-Garde", "Improv", "Minimalism", "Disco", "Electro-Punk", "Krautrock", "New Age", "Wonky",
    "Hip-Hop", "Hip-Hop Beats", "Rap", "Alternative Hip-Hop", "Abstract Hip-Hop", "Nerdcore", "Reggae - Dub", "Spoken", "Spoken Word", "Spoken Weird", "Poetry", "Radio", "Radio Art", "Radio Theater", "Talk Radio", "Interview", "Comedy", "Banter", "Sound Effects"}
SETS = (*GENRES, "other"); SPARE = 1.15


def seconds(s):
    try: return sum(int(v) * 60 ** i for i, v in enumerate(str(s).split(":")[::-1]))
    except ValueError: return 0


def pull():
    r = pd.read_csv(M.DATA / "meta/fma_raw_tracks.csv", low_memory=False); used = set(pd.read_csv(M.DATA / "meta/fma_selected.csv").track.astype(int)) | set(pd.read_csv(M.ROOT / "results/stage_e_music.csv").iloc[:, 0].astype(int))
    r["genres"] = r.track_genres.fillna("[]").map(lambda s: {q["genre_title"] for q in literal.literal_eval(s)}); r["sec"] = r.track_duration.map(seconds); r = r[r.sec.between(125, 480) & (pd.to_numeric(r.track_bit_rate, errors="coerce") >= 192000) & ~r.track_id.isin(used)].sort_values("track_id").sample(frac=1, random_state=M.SEED); taken = set(); pick = []
    for s in SETS:
        n = 200 if s == "other" else 40; q = r[r.genres.map(lambda g: bool(g) and not g & NOT_OTHER if s == "other" else bool(g & GENRES[s])) & ~r.artist_id.isin(taken)].drop_duplicates("artist_id").head(int(n * SPARE)); taken |= set(q.artist_id); pick.append(q.assign(set=s, want=n, order=range(len(q))))
    c = pd.concat(pick); path = lambda q: DIR / "all" / f"{q.track_id:06d}.mp3"; L.run([(L.pull, URL, f"fma_full/{i // 1000:03d}/{i:06d}.mp3", DIR / "all" / f"{i:06d}.mp3", 6_000_000) for i in c.track_id], "stage_h")
    probe = lambda p: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "packet=duration_time", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.count("\n")) * 1152 / 44100 if p.exists() else 0.0          # counted in packets, because the header of a shortened file still states the full length
    with ThreadPoolExecutor(6) as ex: c["here_s"] = list(ex.map(probe, [path(q) for q in c.itertuples()]))
    c = c[c.here_s >= 120].copy(); c["k"] = c.groupby("set").cumcount(); c = c[c.k < c.want]
    for q in c.itertuples(): d = DIR / q.set; d.mkdir(exist_ok=True); path(q).rename(d / path(q).name)
    for p in (DIR / "all").glob("*"): p.unlink()
    (DIR / "all").rmdir(); c["genres"] = c.genres.map(lambda g: "; ".join(sorted(g))); c[["set", "track_id", "artist_id", "artist_name", "track_title", "genres", "track_bit_rate", "track_date_created", "license_title", "here_s"]].to_csv(META, index=False); print(c.groupby("set").agg(n=("track_id", "size"), kbps=("track_bit_rate", "median"), shortest=("here_s", "min")).to_string())


def summary():
    from scipy.stats import fisher_exact; from statsmodels.stats.multitest import multipletests; from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint
    t = pd.read_csv(OUT / "fast.csv", dtype={"item": str}).merge(pd.read_csv(OUT / "ast.csv", dtype={"item": str})[["cond", "item", "ast60"]], on=["cond", "item"]); t["any"] = (t[list(G.DET)] > .5).any(axis=1); t["wf_decoder"] = t.label.isin(["encodec_family", "upsampler_44k1", "upsampler_48k", "suno_family"]); e = t.cond != "other"; rows, per = [], []
    for d in ("any", *G.DET, "wf_decoder"):
        v = t[d] > .5; a, b, n, m = int(v[e].sum()), int(v[~e].sum()), int(e.sum()), int((~e).sum()); lo, hi = confint_proportions_2indep(a, n, b, m, method="newcomb"); rows.append(dict(detector=d, electronic=a, n_electronic=n, other=b, n_other=m, rate_electronic=a / n, rate_other=b / m, diff=a / n - b / m, lo=lo, hi=hi, p=fisher_exact([[a, n - a], [b, m - b]]).pvalue))
        for s, g in t.groupby("cond", sort=False): k = int((g[d] > .5).sum()); l, h = proportion_confint(k, len(g), method="wilson"); per.append(dict(set=s, detector=d, n=len(g), flagged=k, rate=k / len(g), lo=l, hi=h))
    R, P = pd.DataFrame(rows), pd.DataFrame(per); q = R.detector.isin(G.DET); R.loc[q, "p_holm"] = multipletests(R[q].p, method="holm")[1]; R.to_csv(M.ROOT / "results/stage_h_tests.csv", index=False); P.to_csv(M.ROOT / "results/stage_h_genres.csv", index=False); t.to_csv(M.ROOT / "results/stage_h_scores.csv", index=False)
    print(R.round(4).to_string(index=False)); print("\n", P.pivot(index="detector", columns="set", values="flagged").reindex(["any", *G.DET, "wf_decoder"])[list(SETS)].to_string()); print("\ndecoder named:\n", t[t.wf_decoder][["cond", "item", "label", "channel", "spacing_hz", "z_decoder", "z_other"]].to_string(index=False))


if __name__ == "__main__": dict(pull=pull, summary=summary).get(sys.argv[1], lambda: G.run(sys.argv[1], SETS, DIR, OUT, (120,)))()
