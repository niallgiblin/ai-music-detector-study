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


# ---------- whyflagged explain, with a made-up detector ----------
import json, soundfile as sf
from whyflagged import cli, explain as X
from whyflagged.report_html import html


def band(lo, hi, n, seed):
    F = np.fft.rfft(np.random.default_rng(seed).normal(size=n)); f = np.fft.rfftfreq(n, 1 / 44100); F[(f < lo) | (f > hi)] = 0; y = np.fft.irfft(F, n); return .05 * y / y.std()


class Whistle:
    """Flags songs with much of their energy at 1-2 kHz."""
    id, name, hear, limit = "whistle", "Whistle", staticmethod(lambda y: y), .5
    def __init__(self, *_): pass
    def score(self, y): P = np.abs(np.fft.rfft(y)) ** 2; f = np.fft.rfftfreq(len(y), 1 / 16000); return float(1 / (1 + np.exp(-12 * (P[(f > 1050) & (f < 1950)].sum() / P.sum() - self.limit))))


class Deaf:
    """Stands in for lofcz, whose weights would have to be downloaded. Never flags."""
    id, name, hear = "deaf", "Deaf", staticmethod(lambda y: y)
    def score(self, y): return .01


@pytest.fixture
def song(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "Sonics", Whistle); monkeypatch.setattr(X, "SONICS", ["whistle"]); monkeypatch.setattr(X, "Lofcz", Deaf); n = 44100 * 20; own = dict(lead=2 * band(1100, 1900, n, 1), bass=band(50, 400, n, 2), hats=band(5000, 9000, n, 3)); (tmp_path / "stems").mkdir()
    for k, y in own.items(): sf.write(tmp_path / "stems" / f"{k}.wav", y, 44100, subtype="FLOAT")
    sf.write(tmp_path / "song<b>.wav", sum(own.values()), 44100, subtype="FLOAT"); return tmp_path


def test_explain_finds_the_band_and_the_stem(song):
    q = X.explain(song / "song<b>.wav", song / "stems"); d = q["detectors"][0]; assert d["flagged"] and d["bands"]["clear"] and d["stems"]["clear"]
    assert "1000-2000 Hz" in d["bands"]["top"] and d["stems"]["top"] == ["lead"] and d["bands"]["check"]["cleared"] == 4 and "lead" in " ".join(d["text"])


def test_explain_on_the_command_line(song, capsys):
    assert cli.main(["explain", str(song / "song<b>.wav"), "--stems", str(song / "stems"), "--html", str(song / "e.html"), "--json", str(song / "e.json")]) == 0; t = capsys.readouterr().out; assert "1000-2000 Hz" in t and "distributor" in t and "replacement music" in t
    assert "song<b>" not in (song / "e.html").read_text() and "renderExplain(HOST" in (song / "e.html").read_text() and json.loads((song / "e.json").read_text())["detectors"][0]["flagged"]
    (song / "one").mkdir(); assert cli.main(["explain", str(song / "song<b>.wav"), "--music", str(song / "one")]) == 1 and cli.main(["explain", str(song / "missing.wav")]) == 1


def test_nothing_to_explain(song, monkeypatch):
    monkeypatch.setattr(Whistle, "limit", 2); q = X.explain(song / "song<b>.wav"); assert "nothing to explain" in q["summary"] and "bands" not in q["detectors"][0]


def test_every_detector_is_asked(song):
    q = X.explain(song / "song<b>.wav"); assert [d["id"] for d in q["detectors"]] == ["whistle", "deaf"] and "1 of 2" in q["summary"] and "bands" not in q["detectors"][1]


def test_lofcz_listens_between_1_and_8_khz():
    """With made-up weights, so nothing is downloaded: a peak at 3 kHz counts, one at 500 Hz does not. The peak at 6 kHz is always there, because peaks are measured against the strongest one."""
    d = X.Lofcz(); w = np.zeros(3585); k = 1536 - 512; w[k - 2: k + 3] = 5; d.__dict__["weights"] = w, -12.0; t = np.arange(16000 * 30) / 16000; x = (np.random.default_rng(0).normal(size=len(t)) * .01 + .05 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    plain, heard, low = (d.score(x + a * np.sin(2 * np.pi * f * t).astype(np.float32)) for a, f in ((0, 3000), (.05, 3000), (.05, 500))); assert heard > .5 > plain and abs(low - plain) < .02


def test_silent_stem_folder_errors_cleanly(song):
    d = song / "one_active"; d.mkdir()
    x, sr = sf.read(song / "song<b>.wav", dtype="float32")
    sf.write(d / "lead.wav", x, sr, subtype="FLOAT")
    sf.write(d / "empty.wav", np.zeros_like(x), sr, subtype="FLOAT")
    with pytest.raises(ValueError, match="non-silent stems"):
        X.explain(song / "song<b>.wav", d)
    assert cli.main(["explain", str(song / "song<b>.wav"), "--stems", str(d)]) == 1


def test_replacement_music_is_credited():
    j = json.loads((X.MUSIC / "music.json").read_text("utf-8")); credits = (X.MUSIC / "CREDITS.md").read_text("utf-8"); assert sorted(p.name for p in X.MUSIC.glob("*.ogg")) == sorted(q["file"] for q in j) and [q["use"] for q in j].count("check") == 4
    for q in j: assert "/licenses/by/" in q["licence"] or "/publicdomain/zero/" in q["licence"]; assert q["licence"] in credits and q["source"] in credits and q["file"] in credits; assert sf.info(X.MUSIC / q["file"]).duration == pytest.approx(60, abs=.1)
