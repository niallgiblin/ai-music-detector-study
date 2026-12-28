"""The part-swapping behind Stage E, on signals whose answer is known. Run from the repository: python -m pytest tests/test_explain.py"""
import pathlib, sys
import numpy as np, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import explain as E

G = np.random.default_rng(1); SONG, DONOR = G.normal(size=160000).astype(np.float32), G.normal(size=90000).astype(np.float32)


@pytest.mark.parametrize("kind", [E.Time, E.Bands])
def test_swap_ends(kind):
    p = kind(SONG); assert np.abs(p.swap(np.ones(p.n), DONOR) - SONG).max() < 1e-4; assert np.abs(p.swap(np.zeros(p.n), DONOR) - E.fit(DONOR, len(SONG))).max() < 1e-4


def listener(p, w):
    """A detector that weighs how much of each part of the song is present."""
    own = [p.swap(np.eye(p.n)[i], 0 * DONOR) for i in range(p.n)]; e = [(o ** 2).sum() for o in own]; return lambda y: 1 / (1 + np.exp(-sum(a * (y * o).sum() / b for a, o, b in zip(w, own, e))))


@pytest.mark.parametrize("kind", [E.Time, E.Bands])
@pytest.mark.parametrize("how", [E.effects, E.shapley])
def test_known_weights(kind, how):
    p = kind(SONG); w = np.random.default_rng(2).normal(size=p.n) * .5; assert np.abs(how(listener(p, w), p, [DONOR]) - w).max() < .1


def test_a_part_the_detector_cannot_hear_gets_zero():
    """Shapley values must give zero even when the audible parts interact, which is why the bands use them."""
    p = E.Bands(SONG); X = np.abs(np.fft.rfft(SONG)); f = np.fft.rfftfreq(len(SONG), 1 / 16000)
    def score(y): a = np.abs(np.fft.rfft(y)); u, v, w = (np.abs(a - X)[(f > lo) & (f < hi)].mean() for lo, hi in ((1100, 1900), (2200, 3300), (3700, 4800))); return 1 / (1 + np.exp(u * v * w / 1e7 - 1))
    e = E.shapley(score, p, [DONOR], 5); assert np.abs(e[:3]).max() < 1e-2 < np.abs(e[3:6]).min()
