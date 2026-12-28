"""Which part of a song pushes a detector's score up? Swaps parts for ordinary human music and scores again (STAGE_E_PROTOCOL.md).

Works for any detector that is a function from audio to a probability. Parts are never muted: silence raises some scores by itself.
"""
import numpy as np
from scipy import fft
from scipy.linalg import hadamard

EDGES = (0, 200, 500, 1000, 2000, 3500, 5000, 8000)
logit = lambda p: float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))))


def fit(d, n):
    """A donor at the length of the song."""
    return np.tile(d, int(np.ceil(n / len(d))))[:n] if len(d) < n else d[:n]


class Time:
    """Equal windows with a 20 ms crossfade."""
    def __init__(self, x, sr=16000, parts=12):
        self.x, self.n, self.sr = x, parts, sr; e = np.linspace(0, len(x), parts + 1); self.names = [f"{a / sr:.0f}-{b / sr:.0f} s" for a, b in zip(e, e[1:])]
        self.edges = e.round().astype(int); self.fade = int(.02 * sr)

    def swap(self, keep, d):
        k = np.asarray(keep, np.float32); g = np.repeat(k, np.diff(self.edges)); h = self.fade // 2
        for i in np.flatnonzero(np.diff(k)): e = self.edges[i + 1]; g[e - h: e + h] = np.linspace(k[i], k[i + 1], 2 * h)
        return g * self.x + (1 - g) * fit(d, len(self.x))


class Bands:
    """Frequency bands whose filters add up to one, with edges about 3% wide."""
    def __init__(self, x, sr=16000, edges=EDGES):
        self.x, self.n = x, len(edges) - 1; self.names = [f"{a}-{b} Hz" for a, b in zip(edges, edges[1:])]; f = np.fft.rfftfreq(fft.next_fast_len(len(x), real=True), 1 / sr); up = [np.ones_like(f)]
        for e in edges[1:-1]: r = np.clip((f / e - .985) / .03, 0, 1); up.append(.5 - .5 * np.cos(np.pi * r))
        up.append(np.zeros_like(f)); self.H = np.array([a - b for a, b in zip(up, up[1:])], np.float32); self.size = fft.next_fast_len(len(x), real=True); self.X = fft.rfft(np.asarray(x, np.float32), self.size); self.spectra = {}

    def swap(self, keep, d):
        if id(d) not in self.spectra: self.spectra[id(d)] = d, fft.rfft(fit(d, len(self.x)).astype(np.float32), self.size)      # keeps d, so its id stays its own
        g = np.asarray(keep, np.float32) @ self.H; return fft.irfft(g * self.X + (1 - g) * self.spectra[id(d)][1], self.size)[: len(self.x)]


def effects(score, parts, donors, repeats=1, rng=None):
    """Average change in log-odds when a part is the song's own rather than a donor's. A Hadamard design with its mirror image: 32 scores per repeat, up to 15 parts."""
    rng = rng or np.random.default_rng(0); S = hadamard(16)[:, 1:]; out = []
    for _ in range(repeats):
        s = S[:, rng.permutation(15)[: parts.n]] * rng.choice([-1, 1], parts.n); order = rng.permutation(len(donors))
        diff = [logit(score(parts.swap(r > 0, d))) - logit(score(parts.swap(r < 0, d))) for r, d in ((r, donors[order[i % len(donors)]]) for i, r in enumerate(s))]
        out.append(s.T @ np.array(diff) / 16)
    return np.mean(out, 0)


def shapley(score, parts, donors, pairs=10, rng=None):
    """The same question, answered by putting the song's parts back one at a time in random orders, each order also in reverse. A part the detector cannot hear gets exactly zero,
    which the design above does not promise. Costs 1 + pairs x (2 x parts - 1) scores."""
    rng = rng or np.random.default_rng(0); full = logit(score(parts.x)); order = rng.permutation(len(donors)); out = []
    for i in range(pairs):
        d = donors[order[i % len(donors)]]; way = rng.permutation(parts.n); none = logit(score(fit(d, len(parts.x))))
        for w in (way, way[::-1]):
            keep, last, e = np.zeros(parts.n), none, np.zeros(parts.n)
            for j, k in enumerate(w): keep[k] = 1; now = full if j == parts.n - 1 else logit(score(parts.swap(keep, d))); e[k] = now - last; last = now
            out.append(e)
    return np.mean(out, 0)


def without(score, parts, drop, donors):
    """Log-odds after swapping the parts in `drop`, one value per donor."""
    keep = np.ones(parts.n); keep[list(drop)] = 0; return np.array([logit(score(parts.swap(keep, d))) for d in donors])
