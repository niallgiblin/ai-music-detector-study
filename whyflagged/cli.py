"""whyflagged scan <file or folder>... [--html report.html] [--json report.json] [--sonics]
whyflagged compare before.wav after.wav [--html ...] [--json ...]
whyflagged explain song.wav [--stems folder] [--music folder] [--ast] [--html ...] [--json ...]
whyflagged appeal song.wav [--explain] [--stems folder] [--html letter.html] [--json ...]"""
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import __version__, diagnostics as D, findings as F

AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".wma"}
MARK = {"caution": "!", "info": "i", "ok": "-"}


def _scan_loaded(x, sr, fmt, name, sonics=False):
    if not len(x): raise ValueError("no audio in this file")
    m = D.summarise(D.measure(x, sr)); file = dict(name=name, seconds=len(x) / sr, sample_rate=sr, channels=x.shape[1], format=fmt); out = dict(file=file, **m, findings=F.findings(m, file))
    if sonics:
        from .sonics_hook import score
        out["sonics"] = score(x, sr)
    return out


def scan(path, sonics=False, name=None):
    """Everything about one file, as plain numbers and text."""
    x, sr, fmt = D.load(path)
    return _scan_loaded(x, sr, fmt, name or pathlib.Path(path).name, sonics=sonics)


def _try(a):
    try: return scan(*a)
    except (Exception, SystemExit) as e: return dict(error=f"{a[0]}: {e if str(e) else type(e).__name__}")


def compare(before, after):
    """What did one processing step add? Both files, plus the comb test on the difference of their average spectra: that also works when the music hides the comb."""
    xa, sra, fmta = D.load(before); xb, srb, fmtb = D.load(after)
    a = _scan_loaded(xa, sra, fmta, pathlib.Path(before).name); b = _scan_loaded(xb, srb, fmtb, pathlib.Path(after).name)
    q = dict(before=a, after=b, added=None)
    if a["level"]["loudness_lufs"] is None or b["level"]["loudness_lufs"] is None:
        q["summary"] = "One of the files is silent or too short to test which peaks the processing added."; return q
    sec = min(len(xa) / sra, len(xb) / srb)
    avg, tops = [], [D.BAND[1]]
    for x, sr, r in ((xa, sra, a), (xb, srb, b)):
        xc = x[: int(round(sec * sr))] if len(x) > int(round(sec * sr)) else x
        m = D.to_analysis_rate(xc, sr); l = r["level"]["loudness_lufs"]; P = D.spectra((m * 10 ** ((-14 - l) / 20)).astype(np.float32)); loud = P.max(1) > -60
        avg.append(P[loud].mean(0) if loud.any() else P.mean(0)); tops.append((r["cutoff"]["hz"] if r["cutoff"] else sr / 2) - 300)
    top = min(tops)
    if top < D.MIN_TOP: q["summary"] = "The highs of one file stop too early to test which peaks the processing added."; return q
    res, i = D.residual(avg[1] - avg[0], top); s = D.comb_scores(res, i); c = dict(D.attribute(s), band=[D.BAND[0], top]); f = i * D.SR / D.N + D.SR / D.N * np.arange(len(res)); hz, z = s["curve"]
    q["added"] = dict(comb=c, level=b["level"], plots=dict(spectrum=b["plots"]["spectrum"], residual=D.thin(f, res, 820, "max"), periodogram=D.thin(hz, z, 700, "max")), peaks=D.tops(f, res, 15, .002), spacings=D.tops(hz, z, 12, .01))
    q["summary"] = {"none": "The processing added no regular comb.", "hardware": f"The processing added a comb that fits {c['detail']}: most likely hum or converter noise.", "unidentified": f"The processing added a regular comb, {F.fixed(c['spacing_hz'])} Hz apart, that fits no known decoder.",
                    "encodec_family": f"The processing added a comb {F.fixed(c['spacing_hz'])} Hz apart, typical of an EnCodec-type decoder.", "suno_family": f"The processing added a comb {F.fixed(c['spacing_hz'])} Hz apart, like the one in Suno and YuE songs.", "stretch": f"The processing added a comb {F.fixed(c['spacing_hz'])} Hz apart, typical of time-stretching.", "upsampler_44k1": f"The processing added a comb {F.fixed(c['spacing_hz'])} Hz apart, typical of a stem separator or a neural decoder at 44.1 kHz.", "upsampler_48k": f"The processing added a comb {F.fixed(c['spacing_hz'])} Hz apart, typical of a neural decoder at 48 kHz."}[c["label"]]
    return q


def show(r):
    f = r["file"]; print(f"\n{f['name']}  ({F.clock(f['seconds'])}, {f['sample_rate'] / 1000:g} kHz, {f['format']})")
    for q in r["findings"]: print(f"  {MARK[q['level']]} {q['title']}\n      {q['text']}")
    if "sonics" in r: print("  SONICS SpecTTTra 5 s (MIT, flagged above 0.50): " + ", ".join(f"{k} {v:.2f}" + (" (flagged)" if v > .5 else "") for k, v in r["sonics"].items()) + "\n      One open model's opinion (same preprocessing as `whyflagged explain`).")


def show_explained(q):
    a, b = q["heard_s"]; print(f"\n{q['file']['name']}  (listened to {F.clock(a)}-{F.clock(b)})\n{q['summary']}")
    for d in q["detectors"]:
        print(f"\n  {MARK['caution' if d['flagged'] else 'ok']} {d['name']}: {d['score']:.2f}" + (", flagged" if d["flagged"] else ""))
        for t in d.get("text", []): print("      " + t)
        for k in ("bands", "stems"):
            if k in d: w = max(len(p["name"]) for p in d[k]["parts"]); m = max(abs(p["effect"]) for p in d[k]["parts"]) or 1; print(*("      " + p["name"].rjust(w) + f" {p['effect']:+5.1f} " + ("#" if p["effect"] > 0 else "-") * round(abs(p["effect"]) / m * 24) for p in d[k]["parts"]), sep="\n")
    print("\nBars: how far each part moves the score, in log-odds. # pushes towards AI, - towards human.\n" + F.texts()["explain_note"])


def main(argv=None):
    p = argparse.ArgumentParser(prog="whyflagged", description="Measures what could make an AI-music detector flag a file, and explains it. Gives no AI score."); p.add_argument("--version", action="version", version=__version__); sub = p.add_subparsers(dest="do", required=True)
    s = sub.add_parser("scan", help="look at files or folders"); s.add_argument("paths", nargs="+", type=pathlib.Path); s.add_argument("--sonics", action="store_true", help="also run the open SpecTTTra models, if the sonics package is installed")
    c = sub.add_parser("compare", help="what did a processing step change?"); c.add_argument("before", type=pathlib.Path); c.add_argument("after", type=pathlib.Path)
    e = sub.add_parser("explain", help="which frequencies or stems made an open detector flag a song?"); e.add_argument("song", type=pathlib.Path); e.add_argument("--stems", type=pathlib.Path, help="folder with the stems of this song"); e.add_argument("--music", type=pathlib.Path, help="folder with 6 or more songs of your own to swap in, instead of the ones that come with the tool")
    e.add_argument("--ast", action="store_true", help="also ask the 60 s transformer (700 MB download, about 3 minutes a song, no licence stated by its authors)"); e.add_argument("--all", action="store_true", help="explain the detectors that did not flag the song too")
    w = sub.add_parser("appeal", help="write a letter that asks a person to review your song"); w.add_argument("song", type=pathlib.Path); w.add_argument("--explain", action="store_true", help="also ask the open detectors, and print what they said"); w.add_argument("--stems", type=pathlib.Path, help="folder with the stems of this song, for --explain")
    for q in (s, c, e, w): q.add_argument("--html", type=pathlib.Path, help="write a report to open in a browser"); q.add_argument("--json", type=pathlib.Path, help="write the measurements")
    a = p.parse_args(argv); code = 0; note = ""
    if a.do == "appeal" and a.stems and not a.explain: p.error("--stems needs --explain")
    if a.do == "scan":
        files = [(f, a.sonics, str(f.relative_to(d))) if d.is_dir() else (f, a.sonics, f.name if len({p.name for p in a.paths}) == len(a.paths) else str(f)) for d in a.paths for f in (sorted(q for q in d.rglob("*") if q.suffix.lower() in AUDIO and not q.name.startswith(".")) if d.is_dir() else [d])]
        if not files: p.error("no audio files found")
        if len(files) == 1 or a.sonics: R = [_try(f) for f in files]
        else:
            with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2, len(files)))) as ex: R = list(ex.map(_try, files))
        good = [r for r in R if "error" not in r]
        for r in good: show(r)
        for r in R:
            if "error" in r: print("could not read " + r["error"], file=sys.stderr); code = 1
        data = dict(tool="whyflagged", version=__version__, results=good)
        if not good: return 1
    elif a.do == "explain":
        from . import explain as E
        try: q = E.explain(a.song, a.stems, a.music, a.ast, a.all, lambda t: print(t + " ...", file=sys.stderr, flush=True))
        except Exception as x: print(f"could not explain: {x}", file=sys.stderr); return 1
        show_explained(q); data = dict(tool="whyflagged", version=__version__, **q)
    elif a.do == "appeal":
        r = _try((a.song,)); q = None
        if "error" in r: print("could not read " + r["error"], file=sys.stderr); return 1
        show(r)
        if a.explain:
            from . import explain as E
            try: q = E.explain(a.song, a.stems, say=lambda t: print(t + " ...", file=sys.stderr, flush=True))
            except Exception as x: print(f"could not explain: {x}", file=sys.stderr); return 1
            show_explained(q)
        data = dict(tool="whyflagged", version=__version__, appeal=dict(made=datetime.date.today().isoformat(), sha256=hashlib.sha256(a.song.read_bytes()).hexdigest(), result=r, explained=q)); a.html = a.html or pathlib.Path(a.song.stem + ".appeal.html"); note = "\nOpen it in a browser, fill it in, tick your evidence, and print it or save it as a PDF."
    else:
        try: q = compare(a.before, a.after)
        except Exception as e: print(f"could not compare: {e}", file=sys.stderr); return 1
        print("\n" + q["summary"]); new = [f["title"] for f in q["after"]["findings"] if f["level"] != "ok" and f["id"] not in {g["id"] for g in q["before"]["findings"]}]; print("New after processing: " + ("; ".join(new) if new else "nothing")); data = dict(tool="whyflagged", version=__version__, **q)
    if a.json: a.json.write_text(json.dumps(data, indent=1, allow_nan=False), "utf-8"); print(f"\nwrote {a.json}")
    if a.html: from .report_html import html; a.html.write_text(html(data), "utf-8"); print(f"\nwrote {a.html}{note}")
    return code
