"""Stage J, hard Auto-Tune on new songs (STAGE_J_PROTOCOL.md, 30 Dec 2026). The songs are raw multitracks from RawStems v3 (Cambridge-MT library), read from Hugging Face by byte ranges: lead vocals in full, one minute of drums and bass.

    python src/stage_j_new.py choose   data/meta/stage_j_new_songs.csv: songs by artists the study has not used, with a lead vocal, drums and bass
    python src/stage_j_new.py fetch    data/stage_j/new/{vocal,backing}/<song>.flac, one minute each. Resumes.
    python src/stage_j_new.py tune     data/stage_j/new/autotune/<song>.flac, through Auto-Tune Pro. Resumes.
    python src/stage_j_new.py check    whole, in time, processed and without holes? -> data/stage_j/new/check.csv
Then stage_j_score.py cpu|spec|ast new, and summary_new.
"""
import io, json, re, sys, threading, time, unicodedata, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np, pandas as pd, requests, soundfile as sf, soxr
import material as M, stage_j as J

URL, NEW, SONGS, INDEX = "https://huggingface.co/datasets/yongyizang/RawStems/resolve/main/", M.DATA / "stage_j/new", M.DATA / "meta/stage_j_new_songs.csv", M.DATA / "meta/stage_j_new_index.csv"
ZIPS = [f"{t}/RawStems_v3_{t}_{i:02d}.zip" for t, n in (("gold", 3), ("silver", 4), ("bronze", 1), ("others", 5)) for i in range(1, n + 1)]
VOCAL_DB, DRUMS_DB = -2.6, 0.2                                      # medians of the first test's songs: vocal against drums + bass, drums against bass
_url, _lock, _net = {}, threading.Lock(), requests.Session(); _net.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=40, max_retries=3))


def get(z, a, b):
    """Bytes a..b-1 of an archive. The storage address behind the link is reused for ten minutes."""
    for k in range(6):
        with _lock: u, t = _url.get(z, (URL + z, 0))
        if time.time() - t > 600: u = URL + z
        try:
            r = _net.get(u, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=90)
            if r.status_code == 206 and len(r.content) == b - a:
                if u == URL + z:
                    with _lock: _url[z] = (r.url, time.time())
                return r.content
        except requests.RequestException: pass
        with _lock: _url.pop(z, None)
        time.sleep(2 ** k)
    raise IOError(f"{z} {a}-{b}")


class Part(io.RawIOBase):
    """A piece of an archive as a file. ahead: a range to fetch in one go."""
    B = 1 << 20
    def __init__(s, z, at, n): s.z, s.at, s.n, s.p, s.c = z, at, n, 0, {}
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else s.p + o if w == 1 else s.n + o; return s.p
    def ahead(s, a, b):
        i, k = max(0, a) // s.B, min(s.n, b); e = -(-k // s.B); d = get(s.z, s.at + i * s.B, s.at + min(e * s.B, s.n)); s.c.update({i + j: d[j * s.B: (j + 1) * s.B] for j in range(e - i)})
    def readinto(s, buf):
        if s.p >= s.n: return 0
        i, r = divmod(s.p, s.B); i in s.c or s.ahead(i * s.B, (i + 1) * s.B); d = s.c[i][r: r + len(buf)]; buf[: len(d)] = d; s.p += len(d); return len(d)


def track(z, head, size):
    """One FLAC inside an archive. The files are stored uncompressed, after a header of 30 bytes, the name and an extra field."""
    h = get(z, head, head + 30); assert h[:4] == b"PK\3\4"; return Part(z, head + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little"), size)


def section(a, at=None):
    """Mono audio of a track: all of it, or the minute from `at` seconds."""
    p = track(*a); p.ahead(0, p.n if at is None else 1 << 16)
    with sf.SoundFile(io.BufferedReader(p, 1 << 16)) as f:
        assert f.samplerate == 48000, a
        if at is not None: q = p.n / f.frames * 48000; p.ahead(int((at - 4) * q), int((at + 66) * q)); f.seek(min(at * 48000, f.frames))
        x = f.read(-1 if at is None else 60 * 48000, dtype="float32", always_2d=True).mean(1)
    return x


def total(X): n = max(map(len, X)); y = np.zeros(n, np.float32); [np.add(y[: len(x)], x, out=y[: len(x)]) for x in X]; return y


plain = lambda s: re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("&", "and"))


def choose(_):
    rows = []
    def names(z): n = int(_net.get(URL + z, headers={"Range": "bytes=0-0"}, timeout=60).headers["Content-Range"].split("/")[1]); return [(z, i.filename, i.header_offset, i.file_size, i.compress_type) for i in zipfile.ZipFile(io.BufferedReader(Part(z, 0, n), 1 << 16)).infolist()]
    with ThreadPoolExecutor(6) as ex: m = pd.DataFrame([r for v in ex.map(names, ZIPS) for r in v], columns=["zip", "path", "head", "size", "stored"])
    m = m[m.path.str.endswith(".flac") & ~m.path.str.contains("_original_with_bleed")]; assert (m.stored == 0).all(); p = m.path.str.split("/", expand=True); m = m.assign(song=p[0], part=np.where(p[1].eq("Voc") & p[2].eq("LV"), "lead", p[1].map(dict(Rhy="drums", Bass="bass")))); m = m[m.part.notna()]
    t = m.pivot_table(index="song", columns="part", values="size", aggfunc="size", fill_value=0); a, b = [t.index.str.split("|").str[i].map(plain) for i in (0, 1)]; used = [u.split(" - ", 1) for u in J.songs()]; A, T = {plain(u[0]) for u in used}, {plain(u[-1]) for u in used}
    same = pd.Series(b.isin(T), t.index); alias = {x for x in set(a) if same[a == x].sum() > 1}; sec = pd.read_csv(URL + "metadata/songs.csv").set_index("song").mix_sec.reindex(t.index)
    t = t[~a.isin(A | alias) & ~same & (t[["lead", "drums", "bass"]] > 0).all(axis=1) & (sec >= 80)]; t = t.assign(sec=sec[t.index], item=[re.sub(r'[/:"*?<>]', "", s.replace("|", " - ").replace("_", " ")) for s in t.index]); assert t.item.is_unique
    t.reset_index().to_csv(SONGS, index=False); m[m.song.isin(t.index)].drop(columns="stored").to_csv(INDEX, index=False); print(f"{len(t)} songs by {t.index.str.split('|').str[0].nunique()} artists, {len(m[m.song.isin(t.index)])} tracks")


rms = lambda x: float(np.sqrt((x.astype(np.float64) ** 2).mean()))


def fetch_one(a):
    """The minute with most singing, as in stage_j.singing but from the whole song. Drums, bass and vocal at the first test's median balance."""
    song, item, m = a; note = NEW / "notes" / f"{item}.json"
    if note.exists(): return json.loads(note.read_text())
    part = {k: list(g[["zip", "head", "size"]].itertuples(index=False, name=None)) for k, g in m.groupby("part")}
    with ThreadPoolExecutor(4) as ex:
        v = total(list(ex.map(section, part["lead"]))); s = (v[: len(v) // 48000 * 48000].reshape(-1, 48000) ** 2).mean(1); at = int(np.convolve(s, np.ones(60), "valid").argmax()); v = v[at * 48000: (at + 60) * 48000]
        d, b = [total(list(ex.map(lambda t: section(t, at), part[k]))) for k in ("drums", "bass")]
    d, b = [np.pad(x, (0, 60 * 48000 - len(x))) for x in (d, b)]; r = dict(song=song, item=item, at_s=at, sung_s=int((s[at: at + 60] > 1e-3 * s.max()).sum()), vocal=rms(v), drums=rms(d), bass=rms(b))
    if r["vocal"] < 1e-4 or max(r["drums"], r["bass"]) < 1e-4: r["left_out"] = "silent vocal" if r["vocal"] < 1e-4 else "silent drums and bass"
    else:
        k = d if r["bass"] < 1e-4 else b if r["drums"] < 1e-4 else d / r["drums"] * 10 ** (DRUMS_DB / 20) + b / r["bass"]; k = k / rms(k) * 10 ** (-VOCAL_DB / 20); v, k = [soxr.resample(x, 48000, M.SR, quality="VHQ") for x in (v / r["vocal"], k)]
        f = np.linspace(0, 1, M.SR // 100, dtype=np.float32); v[: len(f)] *= f; v[-len(f):] *= f[::-1]; g = .7 / max(np.abs(v).max(), np.abs(k).max()); [sf.write(NEW / n / f"{item}.flac", x * g, M.SR, subtype="PCM_24") for n, x in (("vocal", v), ("backing", k))]
    note.write_text(json.dumps(r)); return r


def fetch(a):
    [(NEW / d).mkdir(parents=True, exist_ok=True) for d in ("vocal", "backing", "autotune", "notes")]; t, m, T = pd.read_csv(SONGS), pd.read_csv(INDEX), time.time(); G = dict(list(m.groupby("song"))); todo = [(r.song, r.item, G[r.song]) for r in t.itertuples()][: int(a[0]) if a else None]; R, bad = [], []
    def safe(j):
        try: return fetch_one(j)
        except Exception as e: return dict(item=j[1], error=f"{type(e).__name__}: {e}"[:200])
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(safe, todo):
            (bad if "error" in r else R).append(r); "error" in r and print("FAILED", r, flush=True)
            if (len(R) + len(bad)) % 20 == 0: print(f"{len(R) + len(bad)}/{len(todo)} {time.time() - T:.0f}s", flush=True)
    out = [r["item"] for r in R if "left_out" in r]; print(f"fetch DONE {len(R)} songs, {len(bad)} failed, left out {len(out)}: {out[:8]}, {time.time() - T:.0f}s", flush=True); sys.exit(bool(bad))


items = lambda: sorted(p.stem for p in (NEW / "vocal").glob("*.flac"))
_at = []


def tune_one(i):
    import pedalboard as pb
    out = NEW / "autotune" / f"{i}.flac"
    if out.exists(): return 0
    if not _at: _at.append(pb.load_plugin("/Library/Audio/Plug-Ins/VST3/Auto-Tune Pro.vst3")); [setattr(_at[0], k, x) for k, x in J.AUTOTUNE.items()]
    x = sf.read(NEW / "vocal" / f"{i}.flac", dtype="float32")[0]; y = _at[0](x[None], M.SR, reset=True)[0]; assert len(y) == len(x) and np.abs(y).max() <= 1, (i, len(y), float(np.abs(y).max())); tmp = out.with_suffix(".part"); sf.write(tmp, y, M.SR, subtype="PCM_24", format="FLAC"); tmp.rename(out); return 1


def tune(_):
    t = time.time()
    with ProcessPoolExecutor(3) as ex: n = sum(ex.map(tune_one, items(), chunksize=8))
    print(f"tune DONE {n} new, {time.time() - t:.0f}s")


def check_one(i):
    x, y, k = [sf.read(NEW / d / f"{i}.flac", dtype="float32")[0] for d in ("vocal", "autotune", "backing")]; assert len(x) == len(y) == len(k) == 60 * M.SR, i
    a, b = [20 * np.log10(J.loud(z, M.SR, 100) + 1e-9) for z in (x, y)]; q = a < -80; return dict(item=i, added_db=float(b[q].max()) if q.any() else np.nan) | J.compare(x, y, M.SR, True)


def check(_):
    with ProcessPoolExecutor(J.WORKERS) as ex: d = pd.DataFrame(ex.map(check_one, items(), chunksize=4))
    d.to_csv(NEW / "check.csv", index=False); b = d[d.problem != ""]; print(f"{len(d)} songs, {len(b)} problems | lag {d.lag_ms.median()} ms, {d.lag_ms.min()} to {d.lag_ms.max()} | loudest output in silent passages {d.added_db.max():.0f} dB\n" + b.to_string() * bool(len(b)))


if __name__ == "__main__": dict(choose=choose, fetch=fetch, tune=tune, check=check)[sys.argv[1]](sys.argv[2:])
