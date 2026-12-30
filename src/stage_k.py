"""Stage K (STAGE_K_PROTOCOL.md): a commercial detector, ACRCloud, on songs that are certainly human.

    python src/stage_k.py tags               the licence in the songs' own tags -> data/stage_k/tags.csv
    python src/stage_k.py choose             the songs, in order -> data/stage_k/songs.csv
    python src/stage_k.py fetch              the songs that are not on this Mac yet -> data/stage_k/fma/*.mp3
    python src/stage_k.py build              what is sent -> data/stage_k/send/<set>/*, results/stage_k/files.csv
    python src/stage_k.py check              every file: length, level, tags, licence, pairs
    python src/stage_k.py send <set>...      sends them to ACRCloud, continues where it stopped. Everything but `control` waits for the gate
    python src/stage_k.py collect            the answers -> results/stage_k/acrcloud.csv
    python src/stage_k.py fast | ast         the open detectors and WhyFlagged on the same files -> results/stage_k/{fast,ast}.csv
    python src/stage_k.py summary            results/stage_k_tests.csv
    python src/stage_k.py delete             removes the sent files from the account
The small version for the free trial: `python src/stage_k.py small` cuts its files, then the same commands with STAGE_K=small in front, for example  STAGE_K=small python src/stage_k.py send control
The access token is read from the macOS keychain. To store it, copy it and run:  security add-generic-password -U -a acrcloud -s acrcloud-stage-k -w "$(pbpaste)"
(The prompt that `-w` alone opens cuts it off after 128 characters.)
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import ast as literal, hashlib, json, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import material as M, download as L, stage_h as H

DIR, OUT = M.DATA / "stage_k", M.ROOT / "results/stage_k"; SEND, SONGS, FILES = DIR / "send", DIR / "songs.csv", OUT / "files.csv"
KINDS, TOTAL, SPARE = ("electronic", "other", "between"), 300, 15; SEC = 120; PAIRS = 50; MADE = ("stems", "codec", "youtube"); ORDER = ("control", "human", "case", *MADE); GATE, CONTROLS = 36, 40; PRICE, MOST_HOURS = .2, 24          # dollars per hour of audio, and the most that may ever be sent: 4.80 dollars
API = os.environ.get("ACR_API", "https://api-v2.acrcloud.com/api"); REGION_API = os.environ.get("ACR_REGION_API", "https://api-{}.acrcloud.com/api"); BOXES = ("stage-k",); SENT = DIR / "sent.csv"
CASES = {"Zao": ("Pillars", "2026", ("The Data Body", "QM4KN2600101"), ("Since Birth", "QM4KN2600102"), ("Indoctrination", "QM4KN2600103"), ("Hopes of Harmony", "QM4KN2600104")),
         "Twice A Man": ("Music for Girls", "1982", *((t, f"SELFA15005{i:02d}") for i, t in enumerate(("Move", "Breathe the Air", "Boy", "Battle", "Russian Tractors", "Decay", "In My Mind", "Dance", "Gentlemen", "Threat"), 1)))}
NOT_MUSIC = {"Noise", "Drone", "Electroacoustic", "Musique Concrete", "Sound Collage", "Audio Collage", "Field Recordings", "Sound Art", "Sound Poetry", "Avant-Garde", "Improv", "Spoken", "Spoken Word", "Spoken Weird", "Poetry", "Radio", "Radio Art", "Radio Theater", "Talk Radio", "Interview", "Comedy", "Banter", "Sound Effects"}          # left out of `between`, which holds the music that Stage H counts as neither electronic nor other
FULL = dict(files=FILES, send=SEND)
if os.environ.get("STAGE_K") == "small": SEC, GATE, CONTROLS, MOST_HOURS, BOXES, SENT, SEND, OUT, FILES = 59, 18, 20, 2, ("stage-k", "stage-k-2"), DIR / "sent_small.csv", DIR / "send_small", OUT / "small", OUT / "small/files.csv"
code = lambda *a: hashlib.sha1("|".join(map(str, (M.SEED, *a))).encode()).hexdigest()          # gives every file a name and a place in the order that say nothing about it


def here(p):
    """Seconds of MP3 that are really in the file. The header of a shortened file still states the full length."""
    q = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "packet=duration_time", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.split()
    return sum(float(v.strip(",")) for v in q if v.strip(",") not in ("", "N/A"))


def tag(b):
    """Licence links in the first bytes of an MP3: does its own tag allow everyone to share and change it? None: no link found, more bytes needed or none there."""
    s = b.replace(b"\0", b"").decode("latin1").lower(); links = set(re.findall(r"creativecommons\.org/(licenses/[a-z-]+|publicdomain/[a-z]+)", s)); return None if not links else links <= {"licenses/by", "licenses/by-sa", "publicdomain/zero"}


def head(i, n=300_000):
    z = L._local.__dict__.setdefault("zips", {}); z = z.get(H.URL) or z.setdefault(H.URL, L.RemoteZip(H.URL)); b = b""
    with z.open(f"fma_full/{i // 1000:03d}/{i:06d}.mp3") as f:
        while len(b) < n and (q := f.read(24_000)):
            b += q
            if (v := tag(b)) is not None: return v          # the link is in the text at the front of the tag, so seldom more than one read
    return None


def catalogue():
    """Every song the catalogue puts under CC BY, BY-SA or CC0 that fits the rules of the protocol."""
    r = pd.read_csv(M.DATA / "meta/fma_raw_tracks.csv", low_memory=False); t, u = r.license_title.fillna("").str.lower(), r.license_url.fillna("").str.lower()
    ok = t.str.contains("attribution|cc0") & ~t.str.contains("noncommercial|non-commercial|noderiv|no deriv|sampling|public domain") & u.str.contains(r"creativecommons\.org/(?:licenses/by(?:-sa)?/|publicdomain/zero/)")
    r["genres"] = r.track_genres.fillna("[]").map(lambda s: {q["genre_title"] for q in literal.literal_eval(s)}); r["sec"] = r.track_duration.map(H.seconds); E = set().union(*H.GENRES.values()); fitted = set(pd.read_csv(M.DATA / "meta/fma_selected.csv").track.astype(int)); r["since"] = pd.to_datetime(r.track_date_created)
    r = r[ok & r.sec.between(125, 480) & (pd.to_numeric(r.track_bit_rate, errors="coerce") >= 192000) & ~r.track_id.isin(fitted) & (r.since < "2017-04-01")].copy(); r["kind"] = ["electronic" if g & E else "other" if g and not g & H.NOT_OTHER else "between" if g and not g & NOT_MUSIC else "" for g in r.genres]; r = r[r.kind != ""]
    P = {int(p.stem): p for d in (M.DATA / "stage_e/music", M.DATA / "stage_i/human", *(M.DATA / "stage_h" / s for s in H.SETS)) for p in sorted(d.glob("*.mp3")) if p.stem.isdigit() and int(p.stem) in set(r.track_id)}
    with ThreadPoolExecutor(8) as ex: P = {i: p for (i, p), s in zip(P.items(), ex.map(here, P.values())) if s >= SEC + .5}
    r["path"] = [str(P[i].relative_to(M.ROOT)) if i in P else "" for i in r.track_id]; r["away"] = r.path == ""; r["key"] = [code("song", i) for i in r.track_id]; return r.sort_values(["away", "key"])


def tags(rounds=5):
    """Reads the licence in the songs' own tags: one song per artist and round, from another album each time, until one agrees with the catalogue."""
    r = catalogue(); f = DIR / "tags.csv"; DIR.mkdir(parents=True, exist_ok=True); T = dict(pd.read_csv(f).values) if f.exists() else {}; t = time.time()
    def one(q):
        for k in range(4):
            try: return q.track_id, {True: "open", False: "closed", None: "none"}[tag((M.ROOT / q.path).read_bytes()[:300_000]) if q.path else head(q.track_id)]
            except Exception as e: L._local.__dict__.pop("zips", None); time.sleep(2 * k); w = type(e).__name__
        return q.track_id, f"failed {w}"
    for n in range(rounds):
        good = set(r.artist_id[r.track_id.map(T) == "open"]); seen = set(zip(r.artist_id[r.track_id.isin(T)], r.album_id[r.track_id.isin(T)])); q = r[~r.artist_id.isin(good) & ~r.track_id.isin(T)]; q = q[[(a, b) not in seen for a, b in zip(q.artist_id, q.album_id)]]; local = q[~q.away]; q = pd.concat([local, q[~q.artist_id.isin(local.artist_id)]]).drop_duplicates(["artist_id"])
        if not len(q): break
        with ThreadPoolExecutor(8) as ex: T |= dict(ex.map(one, q.itertuples()))
        pd.DataFrame(T.items(), columns=["track_id", "licence"]).to_csv(f, index=False); v = r[r.track_id.map(T) == "open"].drop_duplicates("artist_id"); print("round", n + 1, "read", len(q), "| so far", pd.Series(T).value_counts().to_dict(), "| artists with an open song", v.kind.value_counts().to_dict(), f"{time.time() - t:.0f}s", flush=True)
    print("tags DONE", r.artist_id.nunique(), "artists in the catalogue", flush=True)


def choose():
    r = catalogue(); r = r[r.track_id.map(dict(pd.read_csv(DIR / "tags.csv").values)) == "open"]; taken, pick = set(), []
    for k in KINDS: q = r[(r.kind == k) & ~r.artist_id.isin(taken)].drop_duplicates("artist_id").head(TOTAL + SPARE - len(taken)); taken |= set(q.artist_id); pick.append(q.assign(place=range(len(q))))
    c = pd.concat(pick); c["genres"] = c.genres.map(lambda g: "; ".join(sorted(g))); c[["kind", "place", "track_id", "path", "artist_id", "artist_name", "track_title", "genres", "track_bit_rate", "track_date_created", "license_title", "license_url", "track_url"]].to_csv(SONGS, index=False)
    print(c.groupby("kind").agg(listed=("place", "size"), here=("away", lambda a: int((~a).sum())), newest=("since", "max")).to_string()); print("to fetch:", int(c.away.sum()), "| artists", c.artist_id.nunique(), "of", len(c)); print(c.license_title.value_counts().to_string())


def fetch():
    c = pd.read_csv(SONGS); c = c[c.path.isna()]; L.run([(L.pull, H.URL, f"fma_full/{i // 1000:03d}/{i:06d}.mp3", DIR / "fma" / f"{i:06d}.mp3", 6_000_000) for i in c.track_id], "stage_k")


def songs():
    """The final human set: the first songs on the list that are here and long enough. The catalogue has some artists under two numbers, so names count too."""
    c = pd.read_csv(SONGS); c["file"] = [M.ROOT / p if isinstance(p, str) else DIR / "fma" / f"{i:06d}.mp3" for p, i in zip(c.path, c.track_id)]
    with ThreadPoolExecutor(8) as ex: c["here_s"] = list(ex.map(lambda p: here(p) if p.exists() else 0., c.file))
    c = c[c.here_s >= SEC + .1]; same = c.artist_name.map(lambda s: re.sub(r"[\W_]", "", s.lower()) or s); c = c[~same.duplicated()].copy(); c["k"] = c.groupby("kind").cumcount(); return c.head(TOTAL)


def small():
    """For the free trial, which holds 1 hour in each of 2 containers: the first 20 known AI songs and 100 human songs in the order of the full plan, 59 s each, 60 files to a container."""
    if os.environ.get("STAGE_K") != "small": sys.exit(subprocess.run([sys.executable, __file__, "small"], env={**os.environ, "STAGE_K": "small"}).returncode)
    f = pd.read_csv(FULL["files"], dtype=str); f = pd.concat([f[f.set == "control"].head(CONTROLS), f[f.set == "human"].head(100)]).reset_index(drop=True); f["order"] = f.index + 1; f["box"] = [BOXES[i // 60] for i in f.index]
    for q in f.itertuples(): cut(FULL["send"] / q.set / f"{q.name}.mp3", SEND / q.set / f"{q.name}.mp3")
    OUT.mkdir(parents=True, exist_ok=True); f.to_csv(FILES, index=False); print(f.groupby(["box", "set"]).size().to_string()); print(f[f.set == "human"].kind.value_counts().to_dict())


def cut(src, dst):
    if not dst.exists(): dst.parent.mkdir(parents=True, exist_ok=True); subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-t", str(SEC), "-map", "0:a:0", "-c", "copy", "-map_metadata", "-1", "-write_id3v1", "0", "-id3v2_version", "0", str(dst)], check=True)


def make(src, name, state={}):
    """The three processed versions of one file that is already in the human set."""
    import soundfile as sf, soxr, torch
    todo = [m for m in MADE if not (SEND / m / f"{name(m)}.flac").exists()]
    if not todo: return
    x, sr = sf.read(src, dtype="float32", always_2d=True); x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]; x = soxr.resample(x, sr, M.SR, quality="VHQ").astype(np.float32) if sr != M.SR else x
    for m in todo:
        if m == "stems":
            from demucs.apply import apply_model; from demucs.pretrained import get_model
            net = state.setdefault("stems", get_model("htdemucs").eval()); z = torch.from_numpy(x.T.copy()); r = z.mean(0)
            with torch.no_grad(): e = apply_model(net, ((z - r.mean()) / r.std())[None], device="mps", split=True, overlap=.25, shifts=0)[0]
            y = (e * r.std() + r.mean()).sum(0).cpu().numpy().T - 3 * float(r.mean())          # every stem gets the mean back, the song has it once
        elif m == "codec":
            from transformers import EncodecModel
            net = state.setdefault("codec", EncodecModel.from_pretrained("facebook/encodec_48khz").to("mps").eval()); w = soxr.resample(x, M.SR, 48000, quality="VHQ").T; seg = 480000; o = []
            for i in range(0, w.shape[1], seg):
                s = w[:, i: i + seg]; n = s.shape[1]
                with torch.no_grad(): o.append(net(torch.from_numpy(np.pad(s, ((0, 0), (0, seg - n))).astype(np.float32))[None].to("mps"), torch.ones(1, 1, seg, dtype=torch.bool, device="mps"), bandwidth=24.0).audio_values[0, :, :n].cpu().numpy())
            y = soxr.resample(np.concatenate(o, 1).T, 48000, M.SR, quality="VHQ")
        else:
            a, b = DIR / "tmp.wav", DIR / "tmp.m4a"; sf.write(a, x, M.SR, subtype="FLOAT"); subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a), "-c:a", "aac", "-b:a", "128k", str(b)], check=True); subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(b), "-c:a", "pcm_f32le", str(a)], check=True); y = sf.read(a, dtype="float32")[0]; a.unlink(); b.unlink()
        y = np.pad(y, ((0, max(0, len(x) - len(y))), (0, 0)))[: len(x)]; f = SEND / m / f"{name(m)}.flac"; f.parent.mkdir(parents=True, exist_ok=True); sf.write(f, y / max(1., float(np.abs(y).max()) / .9999), M.SR, subtype="PCM_16")
    torch.mps.empty_cache()


def build():
    import soundfile as sf
    H_ = songs(); rows = []; t = time.time(); name = lambda s, i: "k" + code(s, i)[:10]; credit = lambda q: dict(kind=q.kind, track_id=q.track_id, artist=q.artist_name, title=q.track_title, licence=q.license_title, licence_url=q.license_url, page=q.track_url, genres=q.genres, online_since=q.track_date_created)
    for q in H_.itertuples():
        n = name("human", q.track_id); cut(q.file, SEND / "human" / f"{n}.mp3"); rows.append(dict(set="human", name=n, ext="mp3", untouched=n) | credit(q))
    made = [q for q in H_.itertuples() if q.kind != "between" and q.k < PAIRS]
    for j, q in enumerate(made, 1):
        n = name("human", q.track_id); make(SEND / "human" / f"{n}.mp3", lambda m: name(m, q.track_id)); rows += [dict(set=m, name=name(m, q.track_id), ext="flac", untouched=n) | credit(q) for m in MADE]
        if j % 10 == 0: print("processed", f"{j}/{len(made)}", f"{time.time() - t:.0f}s", flush=True)
    for s in ("suno_v5", "suno_v5_5"):
        F = sorted((p for p in (M.DATA / "stage_d/modern_gen" / s).glob("*.mp3") if here(p) >= SEC + .1), key=lambda p: code("control", p.stem))[:20]
        for p in F: n = name("control", p.stem); cut(p, SEND / "control" / f"{n}.mp3"); rows.append(dict(set="control", name=n, ext="mp3", kind=s, title=p.stem, artist="Suno", licence="CC BY 4.0", licence_url="https://creativecommons.org/licenses/by/4.0/", page="https://huggingface.co/datasets/robertbschuette/suno-ai-music-dataset"))
    for a, (album, year, *T) in CASES.items(): rows += [dict(set="case", name=name("case", c), ext="", kind="reported", artist=a, title=f"{t} ({album}, {year})", isrc=c) for t, c in T]
    f = pd.DataFrame(rows); f["order"] = [ORDER.index(s) if s not in MADE else ORDER.index(MADE[0]) for s in f.set]; f["key"] = [code("order", u if s in MADE else n) for s, u, n in zip(f.set, f.untouched, f.name)]
    f = f.sort_values(["order", "key", "name"]); f["order"] = range(1, len(f) + 1); OUT.mkdir(parents=True, exist_ok=True); f.drop(columns="key").to_csv(FILES, index=False)
    print(f.groupby("set").size().reindex(ORDER).to_string()); print("built", f"{time.time() - t:.0f}s")


def check():
    import soundfile as sf
    f = pd.read_csv(FILES, dtype=str); bad = []; a = f[f.set != "case"]; free = r"licenses/by(?:-sa)?/|publicdomain/zero/"; G = {}
    def one(q):
        p = SEND / q.set / f"{q.name}.{q.ext}"
        if not p.exists(): return p.name, "missing", None
        x, sr = sf.read(p, dtype="float32", always_2d=True); tag = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(p)], capture_output=True, text=True).stdout); tag = {k: v for o in (tag.get("format", {}), *tag.get("streams", [])) for k, v in o.get("tags", {}).items() if k.lower() != "encoder"}; e = 10 * np.log10(np.mean(x ** 2) + 1e-20)
        why = "; ".join(w for w, b in (("length %.1f s" % (len(x) / sr), not SEC - .2 <= len(x) / sr <= SEC + .2), ("quiet %.0f dB" % e, e < -45), (f"tags {tag}", bool(tag)), ("not finite", not np.isfinite(x).all())) if b); return p.name, why, e
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(one, list(a.drop(columns="order").assign(set=a.set).itertuples())))
    bad += [(n, w) for n, w, _ in R if w]; bad += [(n, "licence") for n, u in zip(a.name, a.licence_url) if not pd.Series([str(u).lower()]).str.contains(free).iloc[0]]; h = f[f.set == "human"]
    if f.name.duplicated().any(): bad.append(("names", "not unique"))
    if h.track_id.duplicated().any() or h.artist.str.lower().duplicated().any(): bad.append(("an artist occurs twice", h.artist[h.artist.str.lower().duplicated()].tolist()))
    for m in MADE:
        q = f[f.set == m]
        if not set(q.untouched) <= set(h.name): bad.append((m, "a pair without its untouched song"))
        def pair(p):
            (x, r), y = sf.read(SEND / "human" / f"{p.untouched}.mp3", dtype="float32", always_2d=True), sf.read(SEND / p.set / f"{p.name}.flac", dtype="float32", always_2d=True)[0]
            if r != M.SR: import soxr; x = soxr.resample(x, r, M.SR)
            n = min(len(x), len(y)); u, v = x[:n].mean(1), y[:n].mean(1); g = float(u @ v / (v @ v + 1e-12)); S = lambda z: np.log10((np.abs(np.fft.rfft(z[: n // 44100 * 44100].reshape(-1, 44100)[:, :4096] * np.hanning(4096)))[:, 1:] ** 2).reshape(-1, 64, 32).sum(2) + 1e-9).ravel()
            return p.name, 10 * np.log10(np.mean((u - g * v) ** 2) / np.mean(u ** 2) + 1e-12), np.corrcoef(S(u), S(v))[0, 1]          # a codec may shift the phase of pure tones, so the spectrum counts as well
        with ThreadPoolExecutor(6) as ex: Z = list(ex.map(pair, q.itertuples()))
        D = [d for _, d, _ in Z]; bad += [(n, f"{m}: difference {d:.0f} dB, spectrum {s:.2f}") for n, d, s in Z if d < -90 or d > -3 and s < .8]
        if D: G[m] = (len(D), round(float(np.median(D)), 1), round(float(max(D)), 1))
    print("files", len(a), "| size", f"{sum((SEND / s / f'{n}.{e}').stat().st_size for s, n, e in zip(a.set, a.name, a.ext) if (SEND / s / f'{n}.{e}').exists()) / 1e9:.2f} GB", "| hours", f"{len(a) * SEC / 3600:.1f}"); print("difference from the untouched song in dB (songs, median, largest):", G); print("PROBLEMS" if bad else "no problems", bad[:20])


def token():
    q = subprocess.run(["security", "find-generic-password", "-s", "acrcloud-stage-k", "-w"], capture_output=True, text=True); return os.environ["ACR_TEST_TOKEN"] if "ACR_TEST_TOKEN" in os.environ else q.stdout.strip() or sys.exit('No access token in the keychain. Copy it, then run:  security add-generic-password -U -a acrcloud -s acrcloud-stage-k -w "$(pbpaste)"')


def call(verb, url, **k):
    import requests
    for n in range(6):
        q = requests.request(verb, url, headers={"Authorization": f"Bearer {token()}", "Accept": "application/json"}, timeout=(15, 180), **k)
        if q.status_code == 429 or q.status_code >= 500: time.sleep(5 * 2 ** n); [v[1].seek(0) for v in k.get("files", {}).values()]; continue
        if not q.ok: sys.exit(f"ACRCloud said {q.status_code}: {q.text[:400]}")
        return q.json() if q.content else {}
    sys.exit(f"ACRCloud keeps answering {q.status_code}. Try again later.")


def box(BOX):
    b = [c for c in call("GET", f"{API}/fs-containers", params=dict(name=BOX))["data"] if c["name"] == BOX]
    if len(b) != 1: sys.exit(f"{len(b)} containers are called {BOX}. There must be exactly one.")
    p = b[0].get("policy") or {}; p = json.loads(p) if isinstance(p, str) else p
    if int(b[0].get("engine") or 0) != 5: sys.exit(f"The container {BOX} must have AI Music Detection as its only engine. Any other engine costs extra. It has engine {b[0].get('engine')}.")
    extra = {k: v for k, v in {**p, **b[0]}.items() if re.search("separat|stem|deepright|music_detection", k) and v not in (None, 0, "0", False, "")}
    if extra: sys.exit(f"The container {BOX} has options switched on that may cost extra: {extra}")
    return f"{REGION_API.format(b[0]['region'])}/fs-containers/{b[0]['id']}/files"


def answers(): f = OUT / "acrcloud.csv"; return pd.read_csv(f, dtype={"name": str}) if f.exists() else pd.DataFrame(columns=["name", "set", "state", "flagged"])


def send(sets):
    f = pd.read_csv(FILES, dtype=str); f = f[f.set.isin(sets)]; log = SENT; sent = pd.read_csv(log, dtype=str) if log.exists() else pd.DataFrame(columns=["name", "id"])
    if set(sets) - {"control"}:
        a = answers(); g = a[a.set == "control"]
        if len(g) < CONTROLS or g.flagged.sum() < GATE: sys.exit(f"The gate is not passed: {int(g.flagged.sum())} of {len(g)} known AI songs flagged, and {GATE} of {CONTROLS} are needed.")
    a = answers(); again = set(a.name[a.flagged.isna()]) & set(sent.name.value_counts().loc[lambda n: n == 1].index); J = f[~f.name.isin(sent.name) | f.name.isin(again)]; hours = lambda n: n * SEC / 3600; t = time.time()          # a file that gave an error is sent once more
    print("to send:", len(J), "of", len(f), f"| {hours(len(J)):.1f} hours, about ${hours(len(J)) * PRICE:.2f} | sent before: {hours(len(sent)):.1f} hours", flush=True)
    if hours(len(J) + len(sent)) > MOST_HOURS: sys.exit(f"That would be more than {MOST_HOURS} hours in all. Nothing was sent.")
    U = {b: box(b) for b in (J.box.unique() if "box" in J else BOXES)}
    for k, q in enumerate(J.itertuples(), 1):
        u = U[getattr(q, "box", BOXES[0])]
        if q.set == "case": r = call("POST", u, json=dict(data_type="isrc", isrc=q.isrc, name=q.name))
        else:
            with open(SEND / q.set / f"{q.name}.{q.ext}", "rb") as a: r = call("POST", u, files=dict(file=(f"{q.name}.{q.ext}", a)), data=dict(data_type="audio", name=q.name))
        d = r["data"]; d = d[0] if isinstance(d, list) else d; pd.DataFrame([dict(name=q.name, id=d["id"], set=q.set, at=pd.Timestamp.now().isoformat(timespec="seconds"))]).to_csv(log, mode="a", header=not log.exists(), index=False)
        if k % 20 == 0 or k == len(J): print("sent", f"{k}/{len(J)}", f"{time.time() - t:.0f}s", flush=True)
        time.sleep(.25)


def row(d, S):
    A = {e.get("stem", "original"): e for e in (d.get("results") or {}).get("ai_detection") or []}; o = A.get("original", {}); g = [s.get("ai_probability") for s in o.get("segments") or [] if s.get("ai_probability") is not None]
    return dict(name=S[d["id"]][0], set=S[d["id"]][1], state=d["state"], seconds=d.get("duration"), verdict=o.get("prediction"), flagged=float(o["prediction"] == "ai_generated") if o else np.nan, probability=o.get("ai_probability"), source=o.get("likely_source"), vocals=A.get("vocals", {}).get("ai_probability"), vocals_verdict=A.get("vocals", {}).get("prediction"), accompaniment=A.get("accompaniment", {}).get("ai_probability"), accompaniment_verdict=A.get("accompaniment", {}).get("prediction"), highest_segment=max(g) if g else None, segments=len(g), version=o.get("model_id"))


def collect():
    s = pd.read_csv(SENT, dtype=str).drop_duplicates("name", keep="last"); S = {i: (n, k) for i, n, k in zip(s.id, s.name, s.set)}; D = {}
    f = pd.read_csv(FILES, dtype=str); used = sorted(set(f.box[f.name.isin(s.name)])) if "box" in f else BOXES
    for u in map(box, used):
        n = 1
        while True:
            q = call("GET", u, params=dict(page=n, per_page=100, with_result=1))["data"]; D |= {d["id"]: d for d in q if d["id"] in S}; n += 1
            if len(q) < 100: break
    (DIR / "raw").mkdir(exist_ok=True); (DIR / "raw" / f"{int(time.time())}.json").write_text(json.dumps(list(D.values()))); new = pd.DataFrame([row(d, S) for d in D.values() if int(d["state"]) != 0]); old = answers(); f = pd.concat([old[~old.name.isin(new.name)] if len(new) else old, new]); OUT.mkdir(parents=True, exist_ok=True); f.to_csv(OUT / "acrcloud.csv", index=False)
    print("answers", len(f), "of", len(s), "| still working", sum(int(d["state"]) == 0 for d in D.values())); print(f.groupby("set").agg(n=("name", "size"), answered=("flagged", "count"), flagged=("flagged", "sum")).reindex([o for o in ORDER if o in set(f.set)]).to_string()); print("errors", f[f.flagged.isna()][["name", "set", "state"]].values.tolist()[:10])


def delete():
    s = pd.read_csv(SENT, dtype=str); f = pd.read_csv(FILES, dtype=str); s = s[s.name.isin(answers().name)]; where = s.name.map(dict(zip(f.name, f.box))) if "box" in f else pd.Series(BOXES[0], s.index)
    for b, g in s.groupby(where):
        for i in range(0, len(g), 50): call("DELETE", f"{box(b)}/{','.join(g.id[i: i + 50])}")
    print("deleted from the account:", len(s))


def tests(f, a):
    """-> table of the tests in the protocol. f: files.csv, a: acrcloud.csv"""
    import analyse as A; from scipy import stats; from statsmodels.stats.multitest import multipletests; from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint
    t = f.merge(a[["name", "flagged"]].dropna(), on="name"); v = t.set_index("name").flagged > .5; h = t[t.set == "human"]; R = []
    c = t[t.set == "control"]; R.append(dict(test="gate", n=len(c), flagged=int(v[c.name].sum()), verdict="passed" if v[c.name].sum() >= GATE else "NOT PASSED"))
    if len(h):
        k, n = int(v[h.name].sum()), len(h); lo, hi = proportion_confint(k, n, method="beta"); p = stats.binomtest(k, n, .0008, alternative="greater").pvalue; R.append(dict(test="false positives", n=n, flagged=k, rate=k / n, lo=lo, hi=hi, p=p, verdict="higher than claimed" if p < .05 else "fits the claim"))
        e, o = (v[h.name[h.kind == s]] for s in KINDS[:2]); x, y = int(e.sum()), int(o.sum())
        if len(e) and len(o): lo, hi = confint_proportions_2indep(x, len(e), y, len(o), method="newcomb"); d = x / len(e) - y / len(o); p = stats.fisher_exact([[x, len(e) - x], [y, len(o) - y]]).pvalue; R.append(dict(test="electronic against other", n=len(e), flagged=x, n_control=len(o), flagged_control=y, rate=d, lo=lo, hi=hi, p=p, verdict="flagged more" if p < .05 and d > 0 else "no meaningful difference" if hi < .05 else "not settled"))
    P = []
    for m in MADE:
        q = t[(t.set == m) & t.untouched.isin(v.index)]
        if len(q): x, y = v[q.name].values, v[q.untouched].values; b, c = int((x & ~y).sum()), int((~x & y).sum()); d, lo, hi = A.newcombe_paired(b, c, int((x & y).sum()), int((~x & ~y).sum())); P.append(dict(test=m, n=len(q), flagged=int(x.sum()), n_control=len(q), flagged_control=int(y.sum()), gained=b, lost=c, rate=d, lo=lo, hi=hi, p=stats.binomtest(b, b + c, .5).pvalue if b + c else 1.))
    for r, p in zip(P, multipletests([r["p"] for r in P], method="holm")[1] if P else ()): r["p_holm"] = p; r["verdict"] = "raises flags" if p < .05 and r["gained"] > r["lost"] else "safe" if r["hi"] < .05 else "not settled"
    return pd.DataFrame(R + P)


def summary():
    f, a = pd.read_csv(FILES, dtype=str), answers(); T = tests(f, a); T.to_csv(M.ROOT / "results" / f"stage_k_tests{'_small' if len(BOXES) > 1 else ''}.csv", index=False); print(T.round(4).to_string(index=False)); t = f.merge(a, on=["name", "set"])
    print("\nother verdicts\n", t.groupby("set").agg(n=("name", "size"), flagged=("flagged", "sum"), vocals=("vocals_verdict", lambda s: int((s == "ai_generated").sum())), accompaniment=("accompaniment_verdict", lambda s: int((s == "ai_generated").sum())), a_segment=("highest_segment", lambda s: int((s >= 50).sum())), median=("probability", "median"), highest=("probability", "max")).reindex([o for o in ORDER if o in set(t.set)]).to_string(), "\nversions", t.version.value_counts().to_dict())
    print("\nflagged human songs and cases\n", t[t.set.isin(["human", "case"]) & (t.flagged > .5)][["name", "kind", "artist", "title", "probability", "source"]].to_string(index=False))
    if (OUT / "fast.csv").exists() and (OUT / "ast.csv").exists():
        import stage_g as G
        q = pd.read_csv(OUT / "fast.csv").merge(pd.read_csv(OUT / "ast.csv")[["cond", "item", "ast60"]], on=["cond", "item"]).merge(t[["name", "flagged"]], left_on="item", right_on="name"); q["open"] = (q[list(G.DET)] > .5).any(axis=1); q["decoder"] = q.label.isin(["encodec_family", "upsampler_44k1", "upsampler_48k", "suno_family"]); g = q.groupby("cond"); print("\nopen detectors on the same files\n", pd.concat([g[list(G.DET)].agg(lambda s: int((s > .5).sum())), g[["open", "decoder", "flagged"]].sum()], axis=1).T.to_string()); print(pd.crosstab(q[q.cond == "human"].open, q[q.cond == "human"].flagged))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "send": send(sys.argv[2:] or sys.exit("Say which sets: " + " ".join(ORDER)))
    elif a in ("fast", "ast"): import stage_g as G; G.run(a, ("control", "human", *MADE), SEND, OUT, (SEC,))
    else: dict(small=small, tags=tags, choose=choose, fetch=fetch, build=build, check=check, collect=collect, delete=delete, summary=summary)[a]()
