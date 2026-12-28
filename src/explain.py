"""Which part of a song pushes a detector's score up? Swaps parts for ordinary human music and scores again (STAGE_E_PROTOCOL.md).

The bands, the Shapley values and the swap check live in whyflagged/explain.py, which ships them. Here are the parts that only the study uses.
"""
import pathlib, sys
import numpy as np
from scipy.linalg import hadamard
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from whyflagged.explain import EDGES, Bands, Stems, fit, logit, shapley, without


class Time:
    """Equal windows with a 20 ms crossfade."""
    def __init__(self, x, sr=16000, parts=12):
        self.x, self.n, self.sr = x, parts, sr; e = np.linspace(0, len(x), parts + 1); self.names = [f"{a / sr:.0f}-{b / sr:.0f} s" for a, b in zip(e, e[1:])]
        self.edges = e.round().astype(int); self.fade = int(.02 * sr)

    def swap(self, keep, d):
        k = np.asarray(keep, np.float32); g = np.repeat(k, np.diff(self.edges)); h = self.fade // 2
        for i in np.flatnonzero(np.diff(k)): e = self.edges[i + 1]; g[e - h: e + h] = np.linspace(k[i], k[i + 1], 2 * h)
        return g * self.x + (1 - g) * fit(d, len(self.x))


def effects(score, parts, donors, repeats=1, rng=None):
    """Average change in log-odds when a part is the song's own rather than a donor's. A Hadamard design with its mirror image: 32 scores per repeat, up to 15 parts."""
    rng = rng or np.random.default_rng(0); S = hadamard(16)[:, 1:]; out = []
    for _ in range(repeats):
        s = S[:, rng.permutation(15)[: parts.n]] * rng.choice([-1, 1], parts.n); order = rng.permutation(len(donors))
        diff = [logit(score(parts.swap(r > 0, d))) - logit(score(parts.swap(r < 0, d))) for r, d in ((r, donors[order[i % len(donors)]]) for i, r in enumerate(s))]
        out.append(s.T @ np.array(diff) / 16)
    return np.mean(out, 0)
