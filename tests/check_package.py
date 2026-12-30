"""Does the installed package work? Run by .github/workflows/publish.yml in an empty folder, before anything goes to PyPI:  python ../tests/check_package.py"""
import json, pathlib, subprocess, sys
import numpy as np, soundfile as sf, whyflagged

here = pathlib.Path(whyflagged.__file__).resolve(); assert "site-packages" in str(here), f"this is not the installed package: {here}"
SR, n = 44100, 20 * 44100; X = np.fft.rfft(np.random.default_rng(0).normal(size=n)); X /= np.sqrt(np.maximum(np.arange(len(X)), 50)); x = np.fft.irfft(X, n); x *= .1 / x.std(); t = np.arange(n) / SR
sf.write("plain.wav", x, SR); sf.write("combed.wav", x + .0012 * sum(np.sin(2 * np.pi * f * t + f) for f in range(5100, 16000, 150)), SR)


def run(*a):
    p = subprocess.run([sys.executable, "-m", "whyflagged", *a], capture_output=True, text=True); print(p.stdout[-600:], p.stderr[-600:]); return p.returncode


assert run("--version") == 0 and run("scan", "plain.wav", "combed.wav", "--json", "s.json", "--html", "s.html") == 0
got = {r["file"]["name"]: r["comb"]["label"] for r in json.loads(pathlib.Path("s.json").read_text("utf-8"))["results"]}; assert got == {"plain.wav": "none", "combed.wav": "encodec_family"}, got
assert run("compare", "plain.wav", "combed.wav", "--html", "c.html") == 0 and run("appeal", "combed.wav") == 0
assert "Request for a review by a person" in pathlib.Path("combed.appeal.html").read_text("utf-8")
assert len(list((here.parent / "assets/music").glob("*.ogg"))) == 12; print("the package works:", whyflagged.__version__, "on Python", sys.version.split()[0], sys.platform)
