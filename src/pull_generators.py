# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow", "requests"]
# ///
"""The Stage G songs that are downloaded (STAGE_G_PROTOCOL.md): 40 each of DiffRhythm, YuE, Udio v1.5 and Udio from 2025.

    uv run --no-project src/pull_generators.py      -> data/stage_g/<generator>/*.mp3 and data/meta/stage_g_selected.csv
DiffRhythm and YuE: ArtifactBench v1 (intrect/artifactbench on Hugging Face, CC BY-NC 4.0). One shard of 100 songs each, deleted afterwards.
Udio: ai-music/ai-music-deduplicated. The version is what the file's own artist tag says, checked against the creation date, because the names of datasets have been wrong twice.
The audio is only scored, never passed on. Runs outside the study's environment because only this step needs pyarrow.
"""
import csv, hashlib, json, pathlib, random, re
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq, requests

ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "data/stage_g"; TAKE = 40; SEED = 20261228; HF = "https://huggingface.co/datasets/"
SHARD = {"diffrhythm": ("mom_diffrythm", 18), "yue": ("mom_yue", 24)}; TARS = range(0, 33, 3); FIRST = 60                              # the first 60 songs of every third Udio archive
UDIO = {"udio_v1_5": lambda r: r["tag"] == "Udio v1.5" and "2024-07" <= r["created"][:7] <= "2024-12", "udio_2025": lambda r: r["tag"] == "Udio" and r["created"] >= "2025"}


def save(name, rows):
    d = OUT / name; d.mkdir(parents=True, exist_ok=True); out = []
    for r in rows: b = r.pop("audio"); (d / f"{r['item']}.mp3").write_bytes(b); out.append(dict(cond=name, **r, bytes=len(b), sha256=hashlib.sha256(b).hexdigest()))
    print(name, len(out), flush=True); return out


def shard(a):
    name, (source, k) = a; f = OUT / f"{k:03d}.parquet"; OUT.mkdir(parents=True, exist_ok=True)
    with requests.get(f"{HF}intrect/artifactbench/resolve/main/ai_tracks/shard_{k:03d}.parquet", stream=True, timeout=60) as r, open(f, "wb") as o:
        r.raise_for_status(); [o.write(b) for b in r.iter_content(1 << 20)]
    t = sorted((r for r in pq.read_table(f).to_pylist() if r["source"] == source and r["format"] == "mp3"), key=lambda r: r["track_id"]); f.unlink(); random.Random(f"{SEED}{name}").shuffle(t)
    return save(name, [dict(item=re.sub(r"[^\w-]", "_", r["track_id"]), source=source, tag="", created="", seconds="", audio=r["audio_bytes"]) for r in t[:TAKE]])


def artist(b):
    """The artist field of an ID3v2 tag."""
    m = re.search(rb"TPE1(.{4})..(.)", b, re.S)
    if not m: return ""
    raw = b[m.end(): m.end() + int.from_bytes(m[1], "big") - 1]; return raw.decode("utf-16" if m[2] == b"\1" else "utf8", "replace").strip("\0 ")


def listing(k):
    """What is in the first songs of a 20 GB archive, read from its headers only."""
    s = requests.Session(); u = f"{HF}ai-music/ai-music-deduplicated/resolve/main/udio/udio_{k:06d}.tar"; get = lambda a, n: s.get(u, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=60).content; at = 0; out = {}
    while sum("tag" in r and "created" in r for r in out.values()) < FIRST:
        h = get(at, 4608)
        if len(h) < 512 or not h[:512].strip(b"\0"): break
        name = h[:100].rstrip(b"\0").decode(); q = h[124:136]; size = int.from_bytes(q[1:], "big") if q[0] & 0x80 else int(q.rstrip(b"\0 ") or b"0", 8)
        if h[156:157] in (b"0", b"\0"):
            i, ext = name.rsplit(".", 1); r = out.setdefault(i, dict(url=u))
            if ext == "json": j = json.loads(h[512: 512 + size] if size <= 4096 else get(at + 512, size)); r.update(item=re.sub(r"[^\w-]", "_", str(j["id"])), user=j["user_id"], created=str(j["created_at"]), seconds=float(j["duration"] or 0))
            else: r.update(tag=artist(h[512:]), at=at + 512, size=size)
        at += 512 + (size + 511) // 512 * 512
    return [r for r in out.values() if "tag" in r and "item" in r]


def udio():
    with ThreadPoolExecutor(11) as ex: t = sorted((r for q in ex.map(listing, TARS) for r in q), key=lambda r: r["item"])
    out = []
    for name, ok in UDIO.items():
        c = [r for r in t if ok(r) and r["seconds"] >= 120]; random.Random(f"{SEED}{name}").shuffle(c); c = list({r["user"]: r for r in reversed(c)}.values())[::-1][:TAKE]                 # one song per account
        def get(r): b = requests.get(r["url"], headers={"Range": f"bytes={r['at']}-{r['at'] + r['size'] - 1}"}, timeout=120).content; assert len(b) == r["size"]; return dict(item=r["item"], source="ai-music-deduplicated", tag=r["tag"], created=r["created"][:10], seconds=round(r["seconds"], 1), audio=b)
        with ThreadPoolExecutor(8) as ex: out += save(name, list(ex.map(get, c)))
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex: jobs = [ex.submit(udio)] + [ex.submit(shard, a) for a in SHARD.items()]; rows = [r for j in jobs for r in j.result()]
    with open(ROOT / "data/meta/stage_g_selected.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
