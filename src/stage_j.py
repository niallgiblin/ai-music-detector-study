"""Stage J (STAGE_J_PROTOCOL.md): do TONEX, Melodyne, Auto-Tune and Ozone get human music flagged? Files to render, and a check of what comes back.

    python src/stage_j.py prepare          data/stage_j/to_render/{tonex,vocals,ozone}, data/meta/stage_j_vocals.csv, and empty folders in data/stage_j/rendered/
    python src/stage_j.py load [tone]...   opens the TONEX plugin once per tone: pick the capture, switch the rest off, close the window -> data/stage_j/tonex_<tone>.state
    python src/stage_j.py match [tone]...  how close is each capture to Emissary on 12 clips, and at which input level? -> data/stage_j/tonex_trim_<tone>.csv
    python src/stage_j.py render [tone]... all guitar clips through the captures -> data/stage_j/rendered/tonex_<tone>
    python src/stage_j.py calibrate        the one Maximizer gain for all songs -> data/stage_j/ozone_gain.txt
    python src/stage_j.py ozone SET...     ozone_master, ozone_stem_eq, then ozone_unlimiter -> data/stage_j/rendered/<set>. Resumes.
    python src/stage_j.py autotune         the five vocal files through Auto-Tune Pro -> data/stage_j/rendered/autotune. Resumes.
    python src/stage_j.py check [set]...   are all renders there, whole, in time, processed and without holes? -> data/stage_j/check.csv. Scores nothing.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, soxr
from scipy import fft
import material as M, stage_b_material as B

DIR = Path(os.environ.get("STAGE_J", M.DATA / "stage_j")); TODO, DONE, META = DIR / "to_render", DIR / "rendered", M.DATA / "meta/stage_j_vocals.csv"; WORKERS = int(os.environ.get("WORKERS", 4)); SR = M.SR
SETS = {**{f"tonex_{t}": "tonex" for t in M.TONES}, "melodyne": "vocals", "autotune": "vocals", "ozone_master": "ozone", "ozone_stem_eq": "ozone", "ozone_unlimiter": "ozone"}
PER_PART, SECONDS, GAP = 27, 60, 2                                 # songs in one vocal file, seconds of each, silence after each
songs = lambda: M.songs("musdb") + M.songs("musdb_train")


def guitar(i):
    """Dry guitar as the NAM captures got it: 48 kHz, at its own level, in float because some clips peak just above 1."""
    x, sr = sf.read(M.DATA / "egdb_di" / f"{i}.wav", dtype="float32"); y = soxr.resample(x, sr, 48000, quality="VHQ"); sf.write(TODO / "tonex" / f"{i}.wav", y, 48000, subtype="FLOAT"); return len(y) / 48000


def singing(g):
    """The minute with most singing, chosen as in src/check_autotune.py, with 10 ms fades. -> where it starts in the 20-140 s section, audio"""
    v = B.stem(g, ("vocals",)); i = int(np.convolve((v.reshape(-1, SR) ** 2).mean(1), np.ones(SECONDS), "valid").argmax()) * SR; v = v[i: i + SECONDS * SR].copy(); f = np.linspace(0, 1, SR // 100, dtype=np.float32); v[: len(f)] *= f; v[-len(f):] *= f[::-1]; assert np.abs(v).max() < 1, g; return i // SR, v


def stereo_mix(g):
    """Drums, bass and vocals, 20-140 s, in stereo at -23 LUFS: a mix before mastering. Low enough that no song hits the peak limit, so a fixed setting pushes them all equally."""
    home = next(d for d in ("musdb", "musdb_train") if (M.DATA / d / g).exists()); x = np.zeros((120 * SR, 2), np.float32)
    for s in ("drums", "bass", "vocals"): raw = (M.DATA / home / g / f"{s}.wav").read_bytes(); at = raw.index(b"data") + 8; p = np.frombuffer(raw[at: at + (len(raw) - at) // 4 * 4], "<i2").reshape(-1, 2)[20 * SR: 140 * SR]; x[: len(p)] += p / 32768
    sf.write(TODO / "ozone" / f"{g}.flac", M.normalise(x, -23.0), SR, subtype="PCM_24"); return g


def prepare():
    t = time.time(); [(TODO / d).mkdir(parents=True, exist_ok=True) for d in ("tonex", "vocals", "ozone")]; [(DONE / d).mkdir(parents=True, exist_ok=True) for d in SETS]; G = songs()
    with ProcessPoolExecutor(WORKERS) as ex:
        s = list(ex.map(guitar, sorted(int(p.stem) for p in (M.DATA / "egdb_di").glob("*.wav") if int(p.stem) < 1000), chunksize=8)); print(f"tonex: {len(s)} clips, {sum(s) / 60:.0f} min", flush=True)
        V = dict(zip(G, ex.map(singing, G))); W = [g for g in G if np.abs(V[g][1]).max() > 1e-3]; print("no singing, left out:", sorted(set(G) - set(W))); rows = []
        for k in range(0, len(W), PER_PART):
            part, out = f"part_{k // PER_PART + 1}", []
            for g in W[k: k + PER_PART]: at, v = V[g]; rows.append(dict(part=part, start_s=len(out) * (SECONDS + GAP), song=g, song_at_s=20 + at)); out.append(np.r_[v, np.zeros(GAP * SR, np.float32)])
            sf.write(TODO / "vocals" / f"{part}.wav", np.concatenate(out), SR, subtype="PCM_24")
        pd.DataFrame(rows).to_csv(META, index=False); print(f"vocals: {len(rows)} songs in {rows[-1]['part']}", flush=True)
        print(f"ozone: {len(list(ex.map(stereo_mix, G)))} mixes, {time.time() - t:.0f}s", flush=True)


# ---------- TONEX ----------
def tonex(state=None, seconds=6):
    """The plugin makes no sound until its window has been open for a moment, so open it briefly. state: settings saved by `load`."""
    import threading, pedalboard as pb
    v = pb.load_plugin("/Library/Audio/Plug-Ins/VST3/TONEX.vst3")
    def show(s): e = threading.Event(); threading.Timer(s, e.set).start(); v.show_editor(e)
    if seconds: show(seconds)
    if state: v.raw_state = Path(state).read_bytes(); show(seconds)
    return v


def load(tones):
    v = tonex(seconds=0)
    for t in tones or M.TONES: print(f"window open for: {t}", flush=True); v.show_editor(); (DIR / f"tonex_{t}.state").write_bytes(v.raw_state); print(f"saved {t}, {len(v.raw_state)} bytes", flush=True)


def through(v, x, gain=1.0): return v(np.vstack([x, x]) * np.float32(gain), 48000, reset=True)[0]


def esr(a, b, most=480):
    """Error of b against a after matching delay and level, without the first 0.1 s, as in src/check_twins.py."""
    n = min(len(a), len(b)); a, b = a[4800:n], b[4800:n]; k = lag(a, b, most); u, v = (a[: len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[:k]); g = float(u @ v / max(1e-12, v @ v)); return float(((u - g * v) ** 2).sum() / (u ** 2).sum()), k, g


def match(tones):
    """12 clips against all three Emissary settings, so that a mixed-up capture shows; then the input level that fits best."""
    clips = range(10, 241, 20); rd = lambda p: sf.read(p, dtype="float32")[0][:12 * 48000]; X = {i: rd(TODO / "tonex" / f"{i}.wav") for i in clips}; Y = {(t, i): rd(M.DATA / "amp_raw" / f"conv_{t}" / f"{i}.wav") for t in M.TONES for i in clips}
    for t in tones or M.TONES:
        v = tonex(DIR / f"tonex_{t}.state"); out = {i: through(v, X[i]) for i in clips}; print(t, "peak", round(max(float(np.abs(o).max()) for o in out.values()), 3), "| error against Emissary", {s: round(float(np.median([esr(Y[s, i], out[i])[0] for i in clips])), 4) for s in M.TONES}, flush=True)
        rows = []
        for db in range(-12, 13, 2): E = [esr(Y[t, i], through(v, X[i], 10 ** (db / 20))) for i in clips]; rows.append(dict(tone=t, trim_db=db, esr=np.median([e[0] for e in E]), esr_worst=max(e[0] for e in E), lag=np.median([e[1] for e in E]), gain=np.median([e[2] for e in E])))
        d = pd.DataFrame(rows); d.to_csv(DIR / f"tonex_trim_{t}.csv", index=False); print(d.round(4).to_string(index=False), flush=True)


def render(tones):
    """All 240 clips at the plugin's own input level, which fitted best for every tone. These captures come out with inverted polarity, so turn it back."""
    for t in tones or M.TONES:
        v = tonex(DIR / f"tonex_{t}.state"); s = time.time(); out = DONE / f"tonex_{t}"
        for f in sorted((TODO / "tonex").glob("*.wav")):
            x = sf.read(f, dtype="float32")[0]; y = -through(v, x); assert len(y) == len(x), f; sf.write(out / f.name, y, 48000, subtype="FLOAT")
        print(f"{t}: {len(list(out.glob('*.wav')))} clips in {time.time() - s:.0f}s", flush=True)


# ---------- the check ----------
def lag(a, b, most):
    """By how many samples b is later than a: the peak of their cross-correlation, within +-`most`."""
    n = fft.next_fast_len(len(a) + most); c = np.abs(fft.irfft(np.conj(fft.rfft(a, n)) * fft.rfft(b, n), n)); c = np.r_[c[-most:], c[: most + 1]]; return int(c.argmax()) - most


def loud(x, sr, ms=10): n = sr * ms // 1000; return np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1))


def compare(a, b, sr, tuned):
    """Render b against its input a (or, for TONEX, against Emissary). Tuned vocals are matched by their loudness curve, because their waveform has changed."""
    if np.abs(b).max() < 1e-5: return dict(problem="silent")
    k = lag(loud(a, sr, 1) - loud(a, sr, 1).mean(), loud(b, sr, 1) - loud(b, sr, 1).mean(), 500) * sr // 1000 if tuned else lag(a, b, sr // 2)
    u, v = (a, b[k:]) if k >= 0 else (a[-k:], b); n = min(len(u), len(v)); u, v = u[:n], v[:n]; g = float(u @ v / (v @ v)); same = float(((u - g * v) ** 2).sum() / (u ** 2).sum()); p, q = loud(u, sr), loud(v, sr); hole = (p > .05 * p.max()) & (q < 1e-4 * q.max())
    return dict(lag_ms=round(1000 * k / sr, 1), esr=round(same, 5), gain=round(g, 3), holes_ms=int(hole.sum()) * 10, problem="silent holes: demo mode?" if hole.sum() >= 10 else "not processed" if same < 1e-6 else "")


def one(a):
    s, name, f = a; kind = SETS[s]; src = (M.DATA / "amp_raw" / s.replace("tonex", "conv") / f"{name}.wav") if kind == "tonex" else next((TODO / kind).glob(name.replace("[", "[[]") + ".*")); r = dict(set=s, item=name)
    try: (x, sr), (y, sy) = sf.read(src, dtype="float32", always_2d=True), sf.read(f, dtype="float32", always_2d=True)
    except Exception as e: return [r | dict(problem=f"cannot be read: {type(e).__name__}")]
    late = len(y) / sy - len(x) / sr; r |= dict(rate=sy, channels=y.shape[1], longer_s=round(late, 2)); x, y = x.mean(1), y.mean(1); y = y if sy == sr else soxr.resample(y, sy, sr, quality="VHQ")
    if late < -.5: return [r | dict(problem="too short")]
    if kind != "vocals": return [r | compare(x, y, sr, False)]
    w = pd.read_csv(META); w = w[w.part == name]; return [r | dict(item=q.song) | compare(x[i: i + SECONDS * sr], y[i: i + SECONDS * sr], sr, True) for q in w.itertuples() for i in [q.start_s * sr]]


def check(sets):
    J, gone = [], []
    for s in sets or SETS:
        have = {p.stem: p for p in (DONE / s).glob("*.*") if p.suffix.lower() in (".wav", ".flac", ".aif", ".aiff")} if (DONE / s).exists() else {}; want = [p.stem for p in (TODO / SETS[s]).glob("*.*")]
        if not have: print(f"{s:16} nothing yet"); continue
        J += [(s, n, have[n]) for n in want if n in have]; gone += [dict(set=s, item=n, problem="missing") for n in want if n not in have]; odd = sorted(set(have) - set(want)); odd and print(f"{s:16} names that match no input: {odd[:5]}")
    if not J: return
    with ProcessPoolExecutor(WORKERS) as ex: d = pd.DataFrame([q for r in ex.map(one, J, chunksize=2) for q in r] + gone)
    for c in ("lag_ms", "esr"): d[c] = d.get(c, np.nan)
    d.to_csv(DIR / "check.csv", index=False); print(d.assign(ok=d.problem == "").groupby("set", sort=False).agg(files=("item", "size"), ok=("ok", "sum"), lag_ms=("lag_ms", "median"), lag_spread=("lag_ms", lambda x: x.max() - x.min()), esr=("esr", "median"), esr_worst=("esr", "max")).round(4).to_string())
    bad = d[d.problem != ""]; len(bad) and print("\nproblems:\n" + bad.groupby(["set", "problem"]).item.agg(["size", lambda x: ", ".join(map(str, list(x)[:4]))]).to_string())


# ---------- Ozone ----------
OZONE = dict(stab=("Stabilizer", dict(stbl_stereo_main_amount=50.0)), maxi=("Maximizer", {}), stem=("Stem EQ", dict(stemeq_vocals_enable_5=True, stemeq_vocals_frequency_5_hz=3000.0, stemeq_vocals_gain_5_db=3.0)), unl=("Unlimiter", dict(unlimiter_amount=75.1, unlimiter_threshold=-0.1)))
GAIN, _plug = DIR / "ozone_gain.txt", {}


def module(k, **more):
    """One Ozone module with its settings, loaded once per process."""
    import pedalboard as pb
    if k not in _plug: n, s = OZONE[k]; _plug[k] = v = pb.load_plugin(f"/Library/Audio/Plug-Ins/VST3/Ozone 12 {n}.vst3"); [setattr(v, a, b) for a, b in s.items()]
    [setattr(_plug[k], a, b) for a, b in more.items()]; return lambda x: _plug[k](x.T, SR, reset=True).T


def lufs(x): import pyloudnorm; return float(pyloudnorm.Meter(SR).integrated_loudness(x.astype(np.float64)))


def gains(a): f, G = a; x = module("stab")(sf.read(f, dtype="float32")[0]); return [lufs(module("maxi", max_input_gain_db=g)(x)) for g in G]


def calibrate(_):
    """The Maximizer gain at which the median song reaches -9 LUFS, on every third song."""
    F, G = sorted((TODO / "ozone").glob("*.flac"))[::3], [12.0, 14.0, 16.0, 18.0, 20.0]
    with ProcessPoolExecutor(WORKERS) as ex: m = np.median(np.array(list(ex.map(gains, [(f, G) for f in F]))), 0)
    g = round(float(np.interp(-9.0, m, G)), 1); GAIN.write_text(f"{g}\n"); print(len(F), "songs; gain -> median LUFS:", dict(zip(G, m.round(2))), "| chosen:", g, "dB")


def ozone_one(a):
    s, f = a; out = DONE / s / f.name
    if out.exists(): return 0
    if s == "ozone_master": y = module("maxi", max_input_gain_db=float(GAIN.read_text()))(module("stab")(sf.read(f, dtype="float32")[0]))
    elif s == "ozone_stem_eq": y = module("stem")(sf.read(f, dtype="float32")[0])
    else: y = module("unl")(sf.read(DONE / "ozone_master" / f.name, dtype="float32")[0]) * 10 ** (-12 / 20)
    assert np.abs(y).max() <= 1, (s, f.name, float(np.abs(y).max())); tmp = out.with_suffix(".part"); sf.write(tmp, y, SR, subtype="PCM_24", format="FLAC"); tmp.rename(out); return 1


def ozone(sets):
    """ozone_unlimiter needs the ozone_master renders. Resumes."""
    for s in sets:
        t = time.time(); F = sorted((TODO / "ozone").glob("*.flac"))
        with ProcessPoolExecutor(WORKERS) as ex: n = sum(ex.map(ozone_one, [(s, f) for f in F]))
        print(f"{s} DONE {n} new, {time.time() - t:.0f}s", flush=True)


# ---------- Auto-Tune ----------
AUTOTUNE = dict(correction_mode="Auto mode", modern_scale="Chromatic", scale="Chromatic", use_classic_mode_dsp=0.0, retune_speed_ms=0.0, humanize=0.0, flex_tune=0.0, natural_vibrato=0.0, vibrato_shape="(No Vibrato)", transpose=0.0, detune=0.0, formant_correction=True, input_type="Alto-Tenor", wet_dry_mix=100.0, hp_bypass_harmony_player=True, master_bypass=False)


def autotune_one(f):
    import pedalboard as pb
    out = DONE / "autotune" / f.name
    if out.exists(): return f"{f.name} was there"
    v = pb.load_plugin("/Library/Audio/Plug-Ins/VST3/Auto-Tune Pro.vst3"); [setattr(v, k, x) for k, x in AUTOTUNE.items()]; x, sr = sf.read(f, dtype="float32", always_2d=True); assert sr == SR and x.shape[1] == 1
    y = v(x.T, SR, reset=True).T; assert len(y) == len(x) and np.abs(y).max() <= 1, (f.name, len(y) - len(x), float(np.abs(y).max()))
    tmp = out.with_suffix(".part"); sf.write(tmp, y, SR, subtype="PCM_24", format="WAV"); tmp.rename(out); return f"{f.name} {len(y) / SR / 60:.1f} min, peak {np.abs(y).max():.2f}; " + ", ".join(f"{k}={v.parameters[k].string_value}" for k in ("retune_speed_ms", "humanize", "flex_tune", "modern_scale", "input_type"))


def autotune(_):
    with ProcessPoolExecutor(min(WORKERS, 3)) as ex: [print(r, flush=True) for r in ex.map(autotune_one, sorted((TODO / "vocals").glob("*.wav")))]


if __name__ == "__main__": prepare() if sys.argv[1] == "prepare" else dict(load=load, match=match, render=render, check=check, calibrate=calibrate, ozone=ozone, autotune=autotune)[sys.argv[1]](sys.argv[2:])
