"""Fetch only the tracks the study needs (range requests, not whole archives).

    python src/download.py egdb|sonics|fma|musdb|musdb_train
Every selection is seeded and written to data/meta/, so a re-run picks the same tracks.
"""
import re, sys, random, pathlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests
from remotezip import RemoteZip

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, META = ROOT / "data", ROOT / "data" / "meta"
SEED, WORKERS = 20261221, 6
_local = threading.local()


def pull(url, member, dest, max_bytes=None):
    """Copy one member of a remote zip to dest; optionally only its first max_bytes."""
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    cache = _local.__dict__.setdefault("zips", {})
    if url not in cache:
        cache[url] = RemoteZip(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with cache[url].open(member) as src, open(tmp, "wb") as out:
        left = max_bytes or float("inf")
        while left > 0 and (buf := src.read(int(min(1 << 18, left)))):
            out.write(buf); left -= len(buf)
    tmp.rename(dest)
    return "ok"


def run(jobs, label):
    done = fail = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(f, *a): a for f, *a in jobs}
        for fu in as_completed(futs):
            try:
                fu.result(); done += 1
            except Exception as e:
                fail += 1; print(f"{label} FAIL {futs[fu][1]}: {type(e).__name__} {e}", flush=True)
            if (done + fail) % 25 == 0:
                print(f"{label} {done + fail}/{len(jobs)} (failed {fail})", flush=True)
    print(f"{label} DONE ok={done} failed={fail}", flush=True)


def egdb():
    def get(fid, name):
        dest = DATA / "egdb_di" / name
        if dest.exists() and dest.stat().st_size > 1000: return
        r = requests.get("https://drive.usercontent.google.com/download",
                         params={"id": fid, "export": "download", "confirm": "t"}, timeout=120)
        r.raise_for_status()
        if r.content[:4] != b"RIFF": raise ValueError("not a WAV (quota page?)")
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(r.content)
    rows = [l.split("\t") for l in (META / "egdb_di.tsv").read_text().split("\n") if l.strip()]
    run([(get, fid, name.strip()) for fid, name in rows], "egdb")


def sonics():
    """AI songs >=120 s. Test split -> positive controls; train split -> fits the Fourier detector."""
    df = pd.read_csv(META / "sonics_fake_songs.csv", usecols=["id", "filename", "duration", "algorithm", "source", "label", "split"])
    df = df[df.duration >= 120]
    base = "https://huggingface.co/datasets/awsaf49/sonics/resolve/main/fake_songs/part_%02d.zip"
    where = {}
    with ThreadPoolExecutor(5) as ex:
        for i, names in ex.map(lambda i: (i, RemoteZip(base % i).namelist()), range(1, 11)):
            where.update({pathlib.PurePath(n).name: (base % i, n) for n in names if n.endswith(".mp3")})
    df["file"] = df.filename.astype(str).map(lambda f: f if f.endswith(".mp3") else f + ".mp3")
    df = df[df.file.isin(where)].drop_duplicates("id")
    print(df.groupby(["split", "algorithm"]).size(), flush=True)
    pick = []
    for (split, algo), g in df[df.split.isin(["train", "test"])].groupby(["split", "algorithm"]):
        n = 160 if split == "train" else 50
        pick.append(g.sample(min(n, len(g)), random_state=SEED))
    pick = pd.concat(pick); pick.to_csv(META / "sonics_selected.csv", index=False)
    run([(pull, *where[f], DATA / "sonics" / s / f) for f, s in zip(pick.file, pick.split)], "sonics")


def fma():
    """Human, pre-2018 full-length tracks. First 6 MB of each is enough for >=120 s."""
    url = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
    infos = [i for i in RemoteZip(url).infolist() if i.filename.endswith(".mp3") and 5_000_000 < i.file_size < 20_000_000]
    infos.sort(key=lambda i: i.filename); random.Random(SEED).shuffle(infos)
    sel = infos[:460]
    split = {i.filename: ("train" if k < 340 else "test") for k, i in enumerate(sel)}
    pd.DataFrame([(pathlib.PurePath(f).stem, s) for f, s in split.items()], columns=["track", "split"]).to_csv(META / "fma_selected.csv", index=False)
    run([(pull, url, f, DATA / "fma" / s / pathlib.PurePath(f).name, 6_000_000) for f, s in split.items()], "fma")


def musdb(part="test", folder="musdb"):
    """First 145 s of drums, bass and vocals for the 50 test songs ('other' is left out: our guitar takes that slot)."""
    url = "https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content"
    names = [n for n in RemoteZip(url).namelist() if re.search(part + r"/.+/(drums|bass|vocals)\.wav$", n) and "__MACOSX" not in n]
    run([(pull, url, n, DATA / folder / re.sub(r"[^\w\- ]", "_", n.split("/")[-2]) / n.split("/")[-1], 145 * 44100 * 4 + 44) for n in sorted(names)], "musdb")


def guitarset_plan():
    """Stage B: a solo and the comping take that belongs to it (same player, piece, key, tempo), ten pairs for each of the six players."""
    url = "https://zenodo.org/api/records/3371780/files/audio_mono-pickup_mix.zip/content"; have = {n for n in RemoteZip(url).namelist() if n.endswith(".wav") and "__MACOSX" not in n}; pick = []
    pair = [(s, s.replace("_solo", "_comp")) for s in sorted(have) if "_solo" in s and s.replace("_solo", "_comp") in have]; name = lambda q: q.split("/")[-1]
    for p in sorted({name(s)[:2] for s, _ in pair}): pick += random.Random(SEED).sample([q for q in pair if name(q[0])[:2] == p], 10)
    return url, [m for q in pick for m in q]


def guitarset():
    url, names = guitarset_plan(); run([(pull, url, m, DATA / "stage_b/guitarset/di" / m.split("/")[-1]) for m in names], "guitarset")


if __name__ == "__main__":
    {"egdb": egdb, "sonics": sonics, "fma": fma, "musdb": musdb, "guitarset": guitarset, "musdb_train": lambda: musdb("train", "musdb_train")}[sys.argv[1]]()
