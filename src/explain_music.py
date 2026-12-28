"""Choose and build the replacement music that `whyflagged explain` ships (rules in STAGE_E_PROTOCOL.md).

    python src/explain_music.py        candidates from FMA -> data/stage_e/music -> whyflagged/assets/music/*.ogg, music.json and CREDITS.md
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys, json, re, subprocess, pathlib, shutil, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soundfile as sf, soxr
import material as M, detectors as D, download as L

POOL = {"Rock": 8, "Pop": 6, "Hip-Hop": 6, "Folk": 6, "Electronic": 6, "International": 4, "Jazz": 4}; READ = 60; TAKE = [("Rock", 4), ("Hip-Hop", 2), ("Folk", 2), ("Electronic", 2), ("International|Jazz", 2)]; CHECK = ("Rock", "Hip-Hop", "Folk", "International|Jazz")
URL = "https://os.unil.cloud.switch.ch/fma/"; OUT = M.DATA / "stage_e/music"; SHIP = M.ROOT / "whyflagged/assets/music"; DETS = ("spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean", "fourier_sonics", "ast60")
OPEN = re.compile(r"creativecommons\.org/(licenses/by/[\d.]+(/[a-z]{2})?|publicdomain/zero/[\d.]+)(?=/|\s|$)")


def member(name):
    """One file of the FMA catalogue, kept in data/meta."""
    p = M.DATA / "meta" / f"fma_{name}"
    if not p.exists(): p.write_bytes(L.RemoteZip(URL + "fma_metadata.zip").read(f"fma_metadata/{name}"))
    return p


def candidates():
    """Songs that both the catalogue and the file's own tag put under CC BY or CC0. The two often disagree, and which one is current is unknown."""
    d = pd.read_csv(member("tracks.csv"), index_col=0, header=[0, 1], low_memory=False); t = d["track"].assign(artist=d[("artist", "name")]); raw = pd.read_csv(member("raw_tracks.csv"), index_col="track_id", low_memory=False)
    used = set(pd.read_csv(M.DATA / "meta/fma_selected.csv").track.astype(int)); t["license"] = raw.license_url.reindex(t.index)
    t = t[t.license.fillna("").str.contains(OPEN) & (t.duration >= 150) & ~t.index.isin(used)].sort_index().sample(frac=1, random_state=M.SEED).drop_duplicates("artist"); t = pd.concat([t[t.genre_top == g].head(READ) for g in POOL])
    head = {i: OUT / f"tags/{i:06d}.mp3" for i in t.index}; L.run([(L.pull, URL + "fma_full.zip", f"fma_full/{i // 1000:03d}/{i:06d}.mp3", p, 300_000) for i, p in head.items()], "tags")
    t["agree"] = [head[i].exists() and tag(head[i])[0] is not None and tag(head[i])[1] is not None for i in t.index]; print("licences agree:", t.groupby("genre_top").agree.agg(["sum", "size"]).to_dict("index")); return pd.concat([t[(t.genre_top == g) & t.agree].head(n) for g, n in POOL.items()])


def tag(p):
    """Licence link and FMA page from a file's own tag."""
    s = " ".join(map(str, json.loads(subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(p)], capture_output=True, text=True).stdout or "{}").get("format", {}).get("tags", {}).values()))
    lic, page = OPEN.search(s), re.search(r"https?://freemusicarchive\.org/music/\S+", s); return "https://" + lic[0] + "/" if lic else None, page[0] if page else None


def excerpt(job):
    """Middle 60 s, mono, 16 kHz, -14 LUFS, as Ogg Vorbis. Returns the page and licence from the file's own tag."""
    i, p = job; q = OUT / f"{i}.ogg"; lic, page = tag(p)
    if not q.exists():
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "f32le", "-ac", "1", "-ar", str(M.SR), "-"], capture_output=True).stdout; x = np.frombuffer(raw, "<f4"); n = 60 * M.SR; a = max(0, (len(x) - n) // 2); y = soxr.resample(M.normalise(x[a: a + n]), M.SR, 16000, quality="VHQ")
        with sf.SoundFile(q, "w", 16000, 1, format="OGG", subtype="VORBIS") as f:
            for k in range(0, len(y), 16000): f.write(y[k: k + 16000])                      # libsndfile can crash on one long Vorbis write
    y = np.tile(sf.read(q, dtype="float32")[0], 2); return i, dict(licence=lic, page=page, seconds=len(y) / 32000), D.to_sonics_format(y, 16000)[0].astype(np.float32), y[: 960000]


if __name__ == "__main__":
    import check_explain as C
    t0 = time.time(); c = candidates(); OUT.mkdir(parents=True, exist_ok=True); zip_ = URL + "fma_full.zip"; path = {i: OUT / f"{i:06d}.mp3" for i in c.index}
    L.run([(L.pull, zip_, f"fma_full/{i // 1000:03d}/{i:06d}.mp3", p, 12_000_000) for i, p in path.items()], "music")
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(excerpt, [(i, p) for i, p in path.items() if p.exists()]))
    s = {i: r for i, r, *_ in R}
    for d in DETS:
        f = C.scorer(d)
        for i, _, m, x in R: s[i][d] = f(x if d == "ast60" else m)
    c = c.join(pd.DataFrame(s).T, how="inner"); c["ok"] = c.licence.notna() & c.page.notna() & (c.seconds >= 59.9) & (c[list(DETS)].astype(float) <= .2).all(axis=1); c.to_csv(M.ROOT / "results/stage_e_music.csv", columns=["title", "artist", "genre_top", "license", "licence", "page", *DETS, "ok"])
    print(c[["title", "artist", "genre_top", "licence", *DETS, "ok"]].to_string(float_format="{:.2f}".format)); pick = []
    for g, n in TAKE: q = c[c.ok & c.genre_top.str.fullmatch(g)].head(n); assert len(q) == n, f"too few {g}: {len(q)}"; pick += [(i, r, g in CHECK and k == n - 1) for k, (i, r) in enumerate(q.iterrows())]
    if SHIP.exists(): shutil.rmtree(SHIP)
    SHIP.mkdir(parents=True); J = []
    for k, (i, r, check) in enumerate(sorted(pick, key=lambda p: p[2]), 1): name = f"{k:02d}-{r.genre_top.lower()}.ogg"; shutil.copy(OUT / f"{i}.ogg", SHIP / name); J.append(dict(file=name, title=r.title, artist=r.artist, genre=r.genre_top, licence=r.licence, source=r.page, fma_id=int(i), use="check" if check else "swap"))
    (SHIP / "music.json").write_text(json.dumps(J, indent=1, ensure_ascii=False) + "\n", "utf-8"); kind = lambda u: ("CC BY " if "/by/" in u else "CC0 ") + re.search(r"[\d.]+(/[a-z]{2})?/?$", u)[0].strip("/").replace("/", " ").upper()
    (SHIP / "CREDITS.md").write_text("# Replacement music\n\n`whyflagged explain` swaps parts of your song for these excerpts. All come from the [Free Music Archive](https://freemusicarchive.org) and are free to share under the licences below.\nChanges made: a 60 s excerpt from the middle, mixed to mono, resampled to 16 kHz, set to -14 LUFS and saved as Ogg Vorbis. The artists have not endorsed this tool.\n\n| File | Title | Artist | Licence |\n| --- | --- | --- | --- |\n" + "".join(f"| {j['file']} | [{j['title'].replace('|', '/')}]({j['source']}) | {j['artist'].replace('|', '/')} | [{kind(j['licence'])}]({j['licence']}) |\n" for j in J), "utf-8")
    print((SHIP / "CREDITS.md").read_text("utf-8")); print(sum(p.stat().st_size for p in SHIP.glob("*.ogg")) / 1e6, "MB", f"{time.time() - t0:.0f}s")
