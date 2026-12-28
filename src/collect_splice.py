"""Copy the Splice plugin's own Variation files next to their originals, under the original's name. Runs no detector.

The plugin saves  <original>-var-<01-05>-<date>_<time>.wav             the Variation as downloaded
and, once it is dragged into a DAW,  ..._<tempo>bpm.wav                 a copy matched to the project tempo, which may be stretched

Rules (STAGE_D_PROTOCOL.md): only number 01, only the copy without a tempo, and the first set made for a loop. Later sets are listed, not used.
Nothing is overwritten, and the plugin's folder is only read.

    .venv/bin/python src/collect_splice.py [--dry-run]        writes data/splice/variation/*.wav and data/splice/variations.csv
"""
import argparse, hashlib, pathlib, re, shutil
import numpy as np, pandas as pd, soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPLICE = ROOT / "data" / "splice"
PLUGIN = pathlib.Path.home() / "Library" / "Splice" / "Plug-in" / "samples"
NAME = re.compile(r"(?P<stem>.+)-var-(?P<number>\d+)-(?P<made>\d{8}_\d{6})(?:_(?P<bpm>[\d.]+)bpm)?\.wav$", re.I)
MIN_SECONDS = 8


def md5(p): return hashlib.md5(p.read_bytes()).hexdigest()


def tempo(stem):
    """The tempo in a file name, or None."""
    m = re.search(r"(?:_|Bpm)(\d{2,3})(?=_)", stem)
    return int(m[1]) if m and 45 <= int(m[1]) <= 200 else None


def check(orig, var):
    """Technical problems only: nothing here says how a detector would react."""
    a, b = sf.info(str(orig)), sf.info(str(var)); x = sf.read(var, always_2d=True)[0]; bpm = tempo(orig.stem); out = []
    if b.duration < MIN_SECONDS: out.append(f"shorter than {MIN_SECONDS} s")
    if b.duration > a.duration + .05: out.append("longer than the original")
    if bpm and abs(b.duration * bpm / 60 - round(b.duration * bpm / 60)) > .05: out.append(f"not a whole number of beats at {bpm} BPM")
    if np.sqrt((x ** 2).mean()) < 1e-3: out.append("almost silent")
    if md5(orig) == md5(var): out.append("same file as the original")
    return dict(original_s=round(a.duration, 3), variation_s=round(b.duration, 3), bpm=bpm, beats=round(b.duration * bpm / 60, 2) if bpm else None,
                rate=b.samplerate, format=b.subtype, problems="; ".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plugin-dir", type=pathlib.Path, default=PLUGIN)
    ap.add_argument("--dry-run", action="store_true", help="check and report, copy nothing")
    args = ap.parse_args()
    originals = {p.stem: p for p in sorted((SPLICE / "original").glob("*.wav"))}
    found, notes = {}, []
    for p in sorted(args.plugin_dir.rglob("*.wav")):
        m = NAME.match(p.name)
        if not m: continue
        if m["stem"] not in originals: notes.append(f"no original for {p.name}"); continue
        found.setdefault(m["stem"], []).append((m["made"], m["number"], m["bpm"], p))

    rows, copied = [], 0
    for stem, files in found.items():
        plain = sorted(f for f in files if f[1] == "01" and f[2] is None)
        if not plain: notes.append(f"{stem}: no number 01 without a tempo in its name, so not used"); continue
        if len(plain) > 1: notes.append(f"{stem}: {len(plain)} sets, the first is used ({plain[0][0]})")
        made, _, _, src = plain[0]; dst = SPLICE / "variation" / f"{stem}.wav"
        if dst.exists() and md5(dst) != md5(src): notes.append(f"{stem}: a different file is already there, left alone"); continue
        if not dst.exists():
            copied += 1
            if not args.dry_run: dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
        rows.append(dict(file=dst.name, made=made, **check(originals[stem], src), md5=md5(src), plugin_file=str(src.relative_to(args.plugin_dir))))

    missing = sorted(set(originals) - {r["file"][:-4] for r in rows}, key=str.lower)
    if rows and not args.dry_run: pd.DataFrame(rows).sort_values("made").to_csv(SPLICE / "variations.csv", index=False)
    print(f"{len(rows)} of {len(originals)} originals have a Variation; {'would copy' if args.dry_run else 'copied'} {copied} now, {len(missing)} still to make")
    for r in rows:
        if r["problems"]: print(f"  CHECK {r['file']}: {r['problems']}")
    for n in notes: print("  NOTE", n)
    if missing: print("Still to make:", *missing, sep="\n  ")


if __name__ == "__main__": main()
