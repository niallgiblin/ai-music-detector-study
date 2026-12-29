"""Stage I (STAGE_I_PROTOCOL.md): two comb mistakes of WhyFlagged, and new rules against them, tested on audio that had no part in choosing them.

    python src/stage_i.py pull      400 new human songs -> data/stage_i/human/*.mp3; 100 ACE-Step 1.5 songs made by others -> data/stage_i/acestep_others/*.wav
    python src/stage_i.py test [set]...     every file with WhyFlagged 0.3.1 (commit 1d0f998) and with both new rules (src/stage_i_tested.patch) -> results/stage_i/<set>.csv
    python src/stage_i.py rest      the other 150 of those songs -> data/stage_i/acestep_rest/*.wav, for the second version of the rule
    python src/stage_i.py known     WhyFlagged again on the songs of Stages G and H -> results/stage_i_known.csv
    python src/stage_i.py summary   results/stage_i_summary.csv
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import ast as literal, subprocess, sys, tempfile, time, types, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests
import material as M, download as L, stage_h as H

DIR = M.DATA / "stage_i"; REPO = "https://huggingface.co/datasets/jacobrrak/ace-step-multilingual"; REV = "33baaf5b"


def human():
    r = pd.read_csv(M.DATA / "meta/fma_raw_tracks.csv", low_memory=False); h = pd.read_csv(H.META); used = set(pd.read_csv(M.DATA / "meta/fma_selected.csv").track.astype(int)) | set(pd.read_csv(M.ROOT / "results/stage_e_music.csv").iloc[:, 0].astype(int)) | set(h.track_id)
    r["genres"] = r.track_genres.fillna("[]").map(lambda s: {q["genre_title"] for q in literal.literal_eval(s)}); r["sec"] = r.track_duration.map(H.seconds); E = set().union(*H.GENRES.values())
    r = r[r.sec.between(125, 480) & (pd.to_numeric(r.track_bit_rate, errors="coerce") >= 192000) & ~r.track_id.isin(used) & ~r.artist_id.isin(set(h.artist_id))].sort_values("track_id").sample(frac=1, random_state=M.SEED + 1).drop_duplicates("artist_id")
    e = r[r.genres.map(lambda g: bool(g & E))].head(215); o = r[r.genres.map(lambda g: bool(g) and not g & H.NOT_OTHER)].head(215); c = pd.concat([e.assign(set="electronic"), o.assign(set="other")]); print("chosen", c.set.value_counts().to_dict(), flush=True)
    L.run([(L.pull, H.URL, f"fma_full/{i // 1000:03d}/{i:06d}.mp3", DIR / "human" / f"{i:06d}.mp3", 6_000_000) for i in c.track_id], "stage_i"); c["genres"] = c.genres.map(lambda g: "; ".join(sorted(g))); c[["set", "track_id", "artist_id", "artist_name", "track_title", "genres", "track_bit_rate", "track_date_created", "license_title"]].to_csv(M.DATA / "meta/stage_i_human.csv", index=False)


def acestep(rest=False):
    """Two of the five seeds for each of 10 kinds of music in each of 5 prompt languages. `rest`: the other three, for the second version of the rule."""
    t = [x["path"] for x in requests.get(REPO.replace("co/", "co/api/") + f"/tree/{REV}", params=dict(recursive="true", limit=1000), timeout=60).json() if x["path"].endswith(".wav")]; g = np.random.default_rng(M.SEED); d = {}
    for p in sorted(t): k = p.split("/"); d.setdefault((k[0], k[1]), []).append(p)
    pick = [p for v in d.values() for p in g.choice(v, 2, replace=False)]; where = DIR / ("acestep_rest" if rest else "acestep_others"); where.mkdir(parents=True, exist_ok=True); pick = [p for p in t if p not in set(pick)] if rest else pick
    def one(p):
        f = where / ("__".join(p.split("/")[:3]) + ".wav")
        for k in range(5):
            if f.exists(): return
            try: q = requests.get(f"{REPO}/resolve/{REV}/{p}", timeout=(10, 30)); q.raise_for_status(); f.write_bytes(q.content)
            except requests.RequestException as e: print(f.name, "again:", type(e).__name__, flush=True); time.sleep(3 * k)
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, pick))
    print("ACE-Step 1.5 by others:", len(list(where.glob("*.wav"))), "of", len(pick), flush=True)


# ---------- the test ----------
OUT = M.ROOT / "results/stage_i"; WORKERS = int(os.environ.get("WORKERS", 4)); OLD, TESTED = "1d0f998", "1b5c8562d53f"; RATES = (.8, .95, 1.1, 1.4)


def engines():
    """The engine that was tested (the one before Stage I plus src/stage_i_tested.patch), and the one before. The ACE-Step 1.5 rule in the patch failed: whyflagged/ has only the other one."""
    if not hasattr(engines, "both"):
        git = lambda *a: subprocess.run(["git", "-C", str(M.ROOT), *a], capture_output=True, text=True, check=True).stdout; both = []
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "whyflagged/diagnostics.py"; f.parent.mkdir(); f.write_text(git("show", f"{OLD}:whyflagged/diagnostics.py"), "utf-8")
            for n in ("old_diagnostics", "tested_diagnostics"):
                if both: subprocess.run(["patch", "-s", "-p1", "-i", str(M.ROOT / "src/stage_i_tested.patch")], cwd=d, check=True); assert git("hash-object", str(f)).startswith(TESTED)
                m = types.ModuleType(n); exec(compile(f.read_text("utf-8"), n, "exec"), m.__dict__); both.append(m)
        engines.both = both[1], both[0]
    return engines.both


def middle(x, sr, s=120): n = int(s * sr); a = max(0, (len(x) - n) // 2); return x[a: a + n]


def buzz(x, sr, seed):
    """Mains buzz at 50 Hz: a pulse of random shape, up to 0.04% off, 30 to 50 dB below the song."""
    g = np.random.default_rng(seed); k = np.arange(1, 321); a = k ** -g.uniform(.3, 1) * np.where(k % 2, 1, g.uniform(0, 1)); S = np.zeros(8193, complex); S[k] = a * np.exp(2j * np.pi * g.uniform(size=len(k)) * g.uniform(0, 1)); w = np.fft.irfft(S, 16384); w = np.r_[w, w[0]] / w.std()
    t = np.arange(len(x)) / sr; f = 50 * (1 + g.uniform(-4e-4, 4e-4)); y = np.interp((f * t + 50 * 1e-4 * np.sin(2 * np.pi * t / 90) * 90 / (2 * np.pi)) % 1, np.arange(16385) / 16384, w); return (x + y[:, None] * float(np.sqrt((x ** 2).mean())) * 10 ** (g.uniform(-50, -30) / 20)).astype(np.float32)


def audio(kind, p, arg):
    import soxr; new, _ = engines()
    if kind == "mp3": q = DIR / "mp3" / f"{p.stem}.mp3"; q.parent.mkdir(exist_ok=True); q.exists() or subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-c:a", "libmp3lame", "-b:a", "192k", str(q)], check=True); p = q
    x, sr = new.load(p)[:2]; x = middle(x, sr)
    if kind == "slow": x = soxr.resample(x, 5, 6, quality="VHQ")                                     # 60 Hz becomes 50 Hz
    if kind == "buzz": x = buzz(x, sr, zlib.crc32(p.stem.encode()))
    if kind == "stretch":
        import librosa; to, rate, n = arg; x = middle(x, sr, 60); x = x if sr == to else soxr.resample(x, sr, to, quality="VHQ"); sr = to; x = librosa.effects.time_stretch(x.T.astype(np.float32), rate=rate, n_fft=n).T
    return np.ascontiguousarray(x, np.float32), sr


def job(a):
    s, kind, p, arg, sections = a; sys.path.insert(0, str(M.ROOT)); x, sr = audio(kind, p, arg); r = dict(set=s, item=p.stem, arg="" if arg is None else "/".join(map(str, arg))); new, old = engines(); from whyflagged import findings as F
    for n, E in (("old", old), ("new", new)):
        keep = E.timeline
        if not sections: E.timeline = lambda *_: None
        try: m = E.measure(x, sr)
        finally: E.timeline = keep
        c = m["comb"]; r |= {f"{n}_label": c["label"] if c else "not testable", f"{n}_hz": c["spacing_hz"] if c else 0.0, f"{n}_z": c["strength"] if c else 0.0, f"{n}_channel": c["channel"] if c else ""}
        if sections: r[f"{n}_sections"] = len(F.spans(m["timeline"]))
    return r


def sets():
    h = pd.read_csv(M.DATA / "meta/stage_i_human.csv"); f = lambda s: [p for i in h[h.set == s].track_id if (p := DIR / "human" / f"{i:06d}.mp3").exists()]; g = np.random.default_rng(M.SEED); amps = sorted((M.DATA / "amp_raw").rglob("*.wav")); e, o = f("electronic"), f("other"); G = M.DATA / "stage_g"; w = lambda d, q="*.wav": sorted((DIR / d).glob(q)); mix = e[:20] + o[:20]
    return dict(acestep_others=[("file", p, None) for p in w("acestep_others")], acestep_others_mp3=[("mp3", p, None) for p in w("acestep_others")], acestep_vocals=[("file", p, None) for p in w("acestep_new")], acestep_rest=[("file", p, None) for p in w("acestep_rest")], acestep_rest_mp3=[("mp3", p, None) for p in w("acestep_rest")], human_electronic=[("file", p, None) for p in e], human_other=[("file", p, None) for p in o],
        guitar_hum=[("slow", amps[i], None) for i in sorted(g.choice(len(amps), 200, replace=False))], song_buzz=[("buzz", p, None) for p in o[:200]], guitar_hum_2=[("slow", amps[i], None) for i in sorted(np.random.default_rng(M.SEED + 2).choice(np.setdiff1d(np.arange(len(amps)), np.random.default_rng(M.SEED).choice(len(amps), 200, replace=False)), 200, replace=False))], electronic_buzz=[("buzz", p, None) for p in e], stretch_2048=[("stretch", p, (sr, RATES[k % 4], 2048)) for sr in (44100, 48000) for k, p in enumerate(mix)], stretch_1024=[("stretch", p, (44100, RATES[k % 4], 1024)) for k, p in enumerate(mix)],
        stage_g_acestep15=[("file", p, None) for p in sorted((G / "acestep_1_5").glob("*.wav"))],
        **{k: [("file", p, None) for p in sorted((G / k).glob("*.mp3"))] for k in ("udio_v1_5", "udio_2025", "yue", "diffrhythm")})


def test(names):
    """`second` is everything the second version of the ACE-Step rule is tested on."""
    OUT.mkdir(parents=True, exist_ok=True); S = sets(); names = ["acestep_rest", "acestep_rest_mp3", "guitar_hum_2", "electronic_buzz"] if names == ["second"] else names
    for s in names or S:
        t = time.time(); J = [(s, *q, s.startswith("human")) for q in S[s]]
        with ProcessPoolExecutor(WORKERS) as ex: d = pd.DataFrame(ex.map(job, J, chunksize=2))
        d.to_csv(OUT / f"{s}.csv", index=False); print(s, len(d), f"{time.time() - t:.0f}s", flush=True)


def again(a):
    """One song of Stage G or H, cut as it was there. -> its label then, and by WhyFlagged as it is now"""
    import stage_d_score as Q; sys.path.insert(0, str(M.ROOT)); from whyflagged import diagnostics as new; stage, cond, p, sec, was = a; _, raw, sr, _ = Q.build(("file", str(p), sec)); c = new.measure(raw, sr)["comb"] or {}
    return dict(stage=stage, cond=cond, item=p.stem, window=sec, old_label=was, new_label=c.get("label", "not testable"), new_hz=c.get("spacing_hz"), new_z=c.get("strength"), new_channel=c.get("channel", ""))


def known():
    """WhyFlagged on the songs of Stages G and H, for the table in its README."""
    J = []
    for s in "gh":
        d = pd.read_csv(M.ROOT / f"results/stage_{s}/fast.csv", dtype={"item": str})
        for c, g in d.groupby("cond", sort=False):
            f = {p.stem: p for p in (M.DATA / f"stage_{s}" / c).glob("*.*") if p.suffix in (".mp3", ".wav", ".flac")}; w = 30 if c == "acestep_1_5" or (g.window != 120).all() else 120
            J += [(s, c, f[i], w, l) for i, l in g[g.window == w][["item", "label"]].values]
    with ProcessPoolExecutor(WORKERS) as ex: d = pd.DataFrame(ex.map(again, J, chunksize=2))
    d.to_csv(M.ROOT / "results/stage_i_known.csv", index=False); print(d.groupby(["stage", "cond", "window", "old_label", "new_label"]).size().to_string())


def summary():
    from statsmodels.stats.proportion import proportion_confint; new, _ = engines(); L = set(new.LABELS.values()) - {"acestep_family"}; rows = []
    for p in sorted(OUT.glob("*.csv")):
        d = pd.read_csv(p, dtype={"item": str}); r = dict(set=p.stem, n=len(d))
        for e in ("old", "new"): r |= {f"{e}_decoder": int(d[f"{e}_label"].isin(L).sum()), f"{e}_hum": int((d[f"{e}_label"] == "hardware").sum())}
        r |= dict(new_acestep=int((d.new_label == "acestep_family").sum()), new_stretch=int((d.new_label == "stretch").sum()), changed=int((d.old_label != d.new_label).sum())); r["acestep_lo"], r["acestep_hi"] = proportion_confint(r["new_acestep"], len(d), method="wilson")
        if "new_sections" in d: r |= dict(old_sections=int((d.old_sections > 0).sum()), new_sections=int((d.new_sections > 0).sum()))
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(M.ROOT / "results/stage_i_summary.csv", index=False); print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    do, a = sys.argv[1], sys.argv[2:]; test(a) if do == "test" else {"pull": lambda: (acestep(), human()), "acestep": acestep, "rest": lambda: acestep(True), "human": human, "known": known, "summary": summary}[do]()
