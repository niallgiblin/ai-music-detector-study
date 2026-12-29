"""Which frequencies, or which stem, made an open detector flag this song? Swaps parts of it for ordinary human music and scores again.

The method and its tests: STAGE_E_EXPLAIN.md in the study. Parts are never muted, because silence raises some scores by itself.
Needs the sonics package (see sonics_hook.py) and ffmpeg. The replacement music is in assets/music, with its credits.
"""
import functools, itertools, json, pathlib, shutil, subprocess
import numpy as np
from scipy import fft, ndimage, signal
from . import diagnostics as D

SR = 16000; LIMIT = .5; NEAR = .7
EDGES = (0, 200, 500, 1000, 2000, 3500, 5000, 8000)
MUSIC = pathlib.Path(__file__).with_name("assets") / "music"
SONICS = {"spec_g120": ("SpecTTTra gamma 120 s", "gamma", 120), "spec_a120": ("SpecTTTra alpha 120 s", "alpha", 120), "spec_a5": ("SpecTTTra alpha 5 s", "alpha", 5), "spec_g5": ("SpecTTTra gamma 5 s", "gamma", 5)}
AST = "AI-Music-Detection/ai_music_detection_large_60s"
logit = lambda p: float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))))


# ---------- swapping parts ----------
def fit(d, n):
    """A donor at the length of the song."""
    return np.tile(d, int(np.ceil(n / len(d))))[:n] if len(d) < n else d[:n]


class Bands:
    """Frequency bands whose filters add up to one, with edges about 3% wide."""
    def __init__(self, x, sr=SR, edges=EDGES):
        self.x, self.n = x, len(edges) - 1; self.names = [f"{a}-{b} Hz" for a, b in zip(edges, edges[1:])]; self.size = fft.next_fast_len(len(x), real=True); f = np.fft.rfftfreq(self.size, 1 / sr); up = [np.ones_like(f)]
        for e in edges[1:-1]: r = np.clip((f / e - .985) / .03, 0, 1); up.append(.5 - .5 * np.cos(np.pi * r))
        up.append(np.zeros_like(f)); self.H = np.array([a - b for a, b in zip(up, up[1:])], np.float32); self.X = fft.rfft(np.asarray(x, np.float32), self.size); self.spectra = {}

    def swap(self, keep, d):
        if id(d) not in self.spectra: self.spectra[id(d)] = d, fft.rfft(fit(d, len(self.x)).astype(np.float32), self.size)      # keeps d, so its id stays its own
        g = np.asarray(keep, np.float32) @ self.H; return fft.irfft(g * self.X + (1 - g) * self.spectra[id(d)][1], self.size)[: len(self.x)]


class Stems:
    """The stems of one song. Swapped stems are replaced together by one piece of full music, as loud as they were. `hear` is what happens on the way to the detector."""
    def __init__(self, stems, hear=lambda y: y):
        self.names, self.own = list(stems), np.stack(list(stems.values())); self.n = len(self.own); self.power = (self.own.astype(np.float64) ** 2).mean(1); self.hear = hear; self.x = hear(self.own.sum(0))

    def swap(self, keep, d):
        k = np.asarray(keep, bool); y = self.own[k].sum(0) if k.any() else np.zeros(self.own.shape[1], np.float32)
        if not k.all(): d = fit(d, len(y)); y = y + d * np.sqrt(self.power[~k].sum() / max(float((d.astype(np.float64) ** 2).mean()), 1e-12))
        y = y.astype(np.float32)
        try: y = even(y)
        except ValueError: pass
        return self.hear(y)


def shapley(score, parts, donors, pairs=10, rng=None):
    """Average change in log-odds when a part is the song's own rather than a donor's, putting the parts back one at a time in random orders, each order also in reverse.
    A part the detector cannot hear gets exactly zero. Costs 1 + pairs x (2 x parts - 1) scores."""
    rng = rng or np.random.default_rng(0); full = logit(score(parts.x)); order = rng.permutation(len(donors)); out = []
    for i in range(pairs):
        d = donors[order[i % len(donors)]]; way = rng.permutation(parts.n); none = logit(score(parts.swap(np.zeros(parts.n), d)))
        for w in (way, way[::-1]):
            keep, last, e = np.zeros(parts.n), none, np.zeros(parts.n)
            for j, k in enumerate(w): keep[k] = 1; now = full if j == parts.n - 1 else logit(score(parts.swap(keep, d))); e[k] = now - last; last = now
            out.append(e)
    return np.mean(out, 0)


def without(score, parts, drop, donors):
    """Log-odds after swapping the parts in `drop`, one value per donor."""
    keep = np.ones(parts.n); keep[list(drop)] = 0; return np.array([logit(score(parts.swap(keep, d))) for d in donors])


# ---------- audio on its way to a detector ----------
def mono16(path):
    x, sr, _ = D.load(path); g = int(np.gcd(sr, SR)); return signal.resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32) if len(x) else np.zeros(0, np.float32)


def crop(n, seconds=120):
    """The 120 s that the SONICS test code uses: three quarters of the way into the spare time."""
    k = seconds * SR; a = max(0, int((n - k) / 4 * 3)); return a, min(n, a + k)


def even(x):
    """-14 LUFS, with peaks at most -1 dBFS."""
    l = D.loudness(x[:, None], SR); peak = float(np.abs(x).max(initial=0))
    if l is None or peak < 1e-8: raise ValueError("this audio is silent or too short")
    return (x * min(10 ** ((-14 - l) / 20), 10 ** (-1 / 20) / peak)).astype(np.float32)


def mp3(x):
    """Through a 16 kHz MP3 at about 35 kbps, the format SpecTTTra was trained on. It lowers false flags on good files."""
    if not shutil.which("ffmpeg"): raise ValueError("explain needs ffmpeg, which is not installed")
    raw = ["-f", "f32le", "-ar", str(SR), "-ac", "1"]; peak = max(1.0, float(np.abs(x).max()) / .99); run = lambda a, b: subprocess.run(["ffmpeg", "-v", "error", *a, "-"], input=b, capture_output=True, check=True).stdout
    return (np.frombuffer(run(["-f", "mp3", "-i", "-", *raw], run([*raw, "-i", "-", "-c:a", "libmp3lame", "-q:a", "4", "-f", "mp3"], (x / peak).astype("<f4").tobytes())), "<f4") * peak).astype(np.float32)


def middle(x, seconds=60):
    n = seconds * SR; y = fit(x, max(n, len(x))); a = max(0, (len(x) - n) // 2); return y[a: a + n]


NEEDS = 'explain runs the open detectors themselves, which are not included. Install them with:\n    pip install "sonics @ git+https://github.com/awsaf49/sonics@9156ffa"'


@functools.lru_cache(1)
def device():
    try: import sonics, torch
    except ImportError: raise SystemExit(NEEDS) from None
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Sonics:
    """One of the four published SpecTTTra models (MIT)."""
    hear = staticmethod(mp3)
    def __init__(self, id): self.id = id; self.name, self.kind, self.seconds = SONICS[id]

    def score(self, y):
        import torch
        from .sonics_hook import _model
        m = _model(self.kind, self.seconds, device()); n = self.seconds * SR; y = fit(y, max(len(y), n)); w = y[None, (a := int((len(y) - n) / 4 * 3)): a + n] if self.seconds == 120 else np.stack([y[i: i + n] for i in range(0, len(y) - n + 1, n)])
        with torch.no_grad(): return float(np.mean([v for i in range(0, len(w), 16) for v in torch.sigmoid(m(torch.from_numpy(w[i: i + 16].copy()).to(device()))).float().cpu().numpy().ravel()]))


class Lofcz:
    """lofcz/ai-music-detector (MIT): peaks between 1 and 8 kHz in the average spectrum, weighed by a logistic regression. Own implementation of its published preprocessing."""
    id, name, hear = "lofcz", "lofcz Fourier", staticmethod(lambda y: y)

    @functools.cached_property
    def weights(self):
        from huggingface_hub import hf_hub_download
        z = np.load(hf_hub_download("lofcz/ai-music-detector", "weights.npz", revision="d2180598fed79e3f917e8050a00439982466e5c6"), allow_pickle=False); return z["weights"].ravel().astype(np.float64), float(z["bias"].ravel()[0])

    def score(self, y):
        x = np.pad(np.asarray(y, np.float64), 4096, mode="reflect"); w = signal.get_window("hann", 8192); f = np.lib.stride_tricks.sliding_window_view(x, 8192)[::4096]
        c = np.mean([10 * np.log10(np.clip(np.abs(np.fft.rfft(q * w)) ** 2, 1e-10, 1e6)) for q in f], axis=0)[512:]; r = np.clip(c - np.clip(ndimage.minimum_filter1d(c, 10, mode="nearest"), -45, None), 0, 5)
        a, b = self.weights; return float(1 / (1 + np.exp(-np.clip(r / (r.max() + 1e-6) @ a + b, -500, 500))))


class Ast:
    """The 60 s transformer. Its authors state no licence, so it only runs when asked for. The study scored it on audio stored in 15-bit steps. That is kept here, because full precision can change its verdict."""
    id, name, hear = "ast60", "AST 60 s", staticmethod(middle)

    @functools.cached_property
    def model(self):
        try: from transformers import ASTFeatureExtractor, ASTForAudioClassification
        except ImportError: raise SystemExit("--ast needs the transformers package") from None
        import torch
        m = ASTForAudioClassification.from_pretrained(AST).to(device()).eval(); m = m if device() == "cpu" else m.half(); return m, ASTFeatureExtractor(max_length=6000, mean=-4.855465888977051, std=3.2848217487335205)

    def score(self, y):
        import torch
        m, f = self.model; y = (np.clip(np.round(y * 16384), -32768, 32767) / 16384).astype(np.float32); z = f([y], sampling_rate=SR, return_tensors="pt")["input_values"].to(m.device, m.dtype)
        with torch.no_grad(): return float(m(z).logits.float().softmax(-1)[0, m.config.label2id["ai_generated"]].cpu())


# ---------- replacement music ----------
def files(folder):
    from .cli import AUDIO
    return sorted(p for p in pathlib.Path(folder).iterdir() if p.suffix.lower() in AUDIO and not p.name.startswith("."))


def music(folder=None):
    """-> music that computes the answer, music that only checks it. Your own folder: every third song checks."""
    if folder is None: q = json.loads((MUSIC / "music.json").read_text("utf-8")); return [[even(mono16(MUSIC / j["file"])) for j in q if j["use"] == u] for u in ("swap", "check")]
    p = files(folder)
    if len(p) < 6: raise ValueError(f"{folder} needs at least 6 songs, it has {len(p)}")
    x = [even((y := mono16(f))[slice(*crop(len(y)))]) for f in p]; return [y for i, y in enumerate(x) if i % 3 != 2], x[2::3]


# ---------- the answer ----------
def ask(score, parts, top, pairs, swap, check):
    """Effects of all parts, and whether the `top` strongest really matter more than others, on music that did not choose them."""
    e = shapley(score, parts, swap, pairs); o = [int(i) for i in np.argsort(-e)]; best = sorted(o[:top]); full = logit(score(parts.x)); rest = [c for c in itertools.combinations(range(parts.n), top) if set(c) != set(best)]
    if not rest: raise ValueError(f"need more than {top} parts to compare against alternatives, got {parts.n}")
    if len(rest) > 4: rest = [rest[i] for i in np.random.default_rng(0).choice(len(rest), 4, replace=False)]
    a = without(score, parts, best, check); b = np.stack([without(score, parts, c, check) for c in rest]); better = int((a < b.mean(0)).sum())
    return dict(parts=[dict(name=n, effect=float(v)) for n, v in zip(parts.names, e)], top=[parts.names[i] for i in best], check=dict(tries=len(a), cleared=int((a < 0).sum()), others_tries=int(b.size), others_cleared=int((b < 0).sum()), better=better, drop=float(full - a.mean()), others_drop=float(full - b.mean())), clear=bool(better >= .75 * len(a) and e[best].min() > 0))


def explain(path, stems=None, folder=None, ast=False, every=False, say=lambda t: None):
    """Everything about one song. `stems` is a folder with its stems, `folder` your own replacement music, `every` explains detectors that did not flag it too."""
    x = mono16(path); a, b = crop(len(x)); x = even(x[a:b]); device(); swap, check = music(folder); own = None
    if stems:
        p = files(stems)
        if not 2 <= len(p) <= 8: raise ValueError(f"{stems} needs 2 to 8 stems, it has {len(p)}")
        s = [mono16(f) for f in p]; n = max(map(len, s)); s = np.stack([np.pad(y, (0, n - len(y))) for y in s])[:, slice(*crop(n))]; t = s.sum(0); g = float(np.abs(even(t)).max() / max(np.abs(t).max(), 1e-9)); own = {f.stem: y * g for f, y in zip(p, s) if np.abs(y).max() > 1e-6}
        if len(own) < 2: raise ValueError(f"{stems} needs at least 2 non-silent stems in the analysed window, found {len(own)}")
    out = dict(file=dict(name=pathlib.Path(path).name), heard_s=[a / SR, b / SR], detectors=[])
    for d in [*map(Sonics, SONICS), Lofcz(), *([Ast()] if ast else [])]:
        say(f"asking {d.name}"); h = d.hear(x); p = d.score(h); r = dict(id=d.id, name=d.name, score=p, flagged=p > LIMIT); out["detectors"].append(r)
        if not (r["flagged"] or every): continue
        S, C = ([d.hear(fit(y, max(len(y), len(x)))) for y in q] for q in (swap, check)); say(f"swapping frequencies for {d.name}"); r["bands"] = ask(d.score, Bands(h), 2, 3 if ast and d.id == "ast60" else 10, S, C)
        if own:
            q = Stems(own, d.hear); r["stems_score"] = d.score(q.x)
            if r["stems_score"] > LIMIT or every: say(f"swapping stems for {d.name}"); r["stems"] = ask(d.score, q, 1, 4, swap, check)
        r["text"] = sentences(r)
    out["summary"] = summary(out); return out


def sentences(r):
    """What to say about one detector. Shared by the terminal and the report."""
    t = []; near = lambda p: p <= NEAR; name = lambda q: " and ".join(q["top"])
    if r["flagged"] and near(r["score"]): t.append(f"The score is close to the limit of {LIMIT:g}. Exporting the song again is unlikely to clear it: in the study, inaudible changes to the file cleared none of 10 such flags.")
    for key, what, others in (("bands", "frequencies", "other frequencies"), ("stems", "stem", "the other stems")):
        if key not in r: continue
        q = r[key]; c = q["check"]
        if q["clear"]: t.append(f"The {what} that pushed it up most: {name(q)}." + (f" With {'those' if key == 'bands' else 'it'} swapped for other music, the flag was gone in {c['cleared']} of {c['tries']} tries. With {others} swapped, in {c['others_cleared']} of {c['others_tries']}." if r["flagged"] else ""))
        else: t.append(f"No {'range of frequencies' if key == 'bands' else 'stem'} stands out: swapping the strongest one lowers the score no more than swapping others.")
    if "stems_score" in r and "stems" not in r: t.append(f"Your stems added together are not flagged ({r['stems_score']:.2f}), so no single stem is to blame. Mastering, or a score close to the limit, can make that difference.")
    return t


def summary(o):
    f = [d["name"] for d in o["detectors"] if d["flagged"]]; n = len(o["detectors"])
    return f"{len(f)} of {n} open detectors flag this song: {', '.join(f)}." if f else f"None of the {n} open detectors flags this song, so there is nothing to explain."
