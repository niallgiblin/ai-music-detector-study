"""From measurements to sentences. The sentences live in assets/texts.js, shared with the web page; web/findings.js is a port of this file."""
import functools, json, pathlib, re
from . import diagnostics as D

ASSETS = pathlib.Path(__file__).with_name("assets")


@functools.lru_cache(1)
def texts(): s = (ASSETS / "texts.js").read_text("utf-8"); return json.loads(s[s.index("{"): s.rindex("};") + 1])


def clock(s): s = int(s + .5); return f"{s // 60}:{s % 60:02d}"
def fixed(v): return f"{v:.1f}".removesuffix(".0")
def is_decoder(label): return label in ("encodec_family", "upsampler_44k1")


def fill(id, **v):
    level, title, text = texts()[id]; f = lambda s: re.sub(r"\{(\w+)\}", lambda k: str(v[k[1]]), s)
    return dict(id=id, level=level, title=f(title), text=f(text))


def spans(timeline):
    """Stretches of three or more neighbouring windows with a decoder comb. Empty unless the rest of the song is clearly without it (median strength
    under 4, at most one stray window): on a sparse stem the comb comes and goes with the sound, and that is not a pasted section."""
    if not timeline: return []
    rows = [r for r in timeline["rows"] if r["label"] != "silent"]; rest = sorted(r["decoder"] for r in rows if not is_decoder(r["label"])); out, i, stray = [], 0, 0
    if not rest or len(rest) < len(rows) / 3 or rest[len(rest) // 2] >= 4: return []
    while i < len(rows):
        j = i
        while j < len(rows) and is_decoder(rows[j]["label"]): j += 1
        if j - i >= 3:                                                    # each reading covers 12 s, so the ends reach too far: trim them by the 4 s reading
            a, b = i, j - 1
            while a < b and rows[a]["own"] < 3: a += 1
            while b > a and rows[b]["own"] < 3: b -= 1
            out.append((rows[a]["t"], rows[b]["t"] + timeline["window_s"]))
        else: stray += j - i
        i = max(j, i + 1)
    return out if stray <= 1 else []


def findings(m, file):
    c, L, S, sr, parts, out = m["comb"], m["level"], m["silence"], file["sample_rate"], spans(m["timeline"]), []
    if not (parts and c and c["label"] == "none"): out.append(fill("comb_" + c["label"], hz=fixed(c["spacing_hz"]), detail=c["detail"]) if c else fill("comb_untestable"))
    if parts: out.append(fill("section", spans=", ".join(f"{clock(a)}-{clock(b)}" for a, b in parts)))
    if sr < 32000: out.append(fill("rate_low", khz=fixed(sr / 1000), half=fixed(sr / 2000)))
    if m["cutoff"]: out.append(fill("cutoff_low" if m["cutoff"]["hz"] < 14800 else "cutoff_high", khz=f"{m['cutoff']['hz'] / 1000:.1f}", cause=D.cause(m["cutoff"]["hz"])))
    if S["share"] >= .15 or S["lead_s"] >= 5 or S["trail_s"] >= 5: out.append(fill("silence", percent=int(100 * S["share"] + .5)))
    if file["seconds"] < 120: out.append(fill("short"))
    if L["flat_tops_per_min"] >= 10: out.append(fill("clipping", count=L["flat_tops"]))
    elif L["true_peak_db"] >= .1: out.append(fill("overs", peak=f"{L['true_peak_db']:+.1f}"))
    return sorted(out, key=lambda f: ("caution", "info", "ok").index(f["level"]))
