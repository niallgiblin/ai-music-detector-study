"""pytest tests/test_whyflagged.py

Made-up signals run anywhere. The five real files (human song, humming guitar, separated stem, EnCodec, Suno) need the study's data folder and are skipped without it.
The comparison with the JavaScript version needs node.
"""
import hashlib, json, pathlib, shutil, subprocess
import numpy as np, pytest, soundfile as sf
from whyflagged import cli, diagnostics as D, findings as F
from whyflagged.report_html import html

ROOT = pathlib.Path(__file__).resolve().parents[1]; SR = 44100
ids = lambda r: {f["id"] for f in r["findings"]}


def noise(seconds=20, sr=SR, seed=0):
    """Pink-ish noise at about -20 dBFS: no combs, full bandwidth."""
    n = int(seconds * sr); X = np.fft.rfft(np.random.default_rng(seed).normal(size=n)); X /= np.sqrt(np.maximum(np.arange(len(X)), 50)); x = np.fft.irfft(X, n); return x / x.std() * .1


def teeth(spacing, n, sr=SR, level=.0012, offset=0.0):
    t = np.arange(n) / sr; f = np.arange(np.ceil(5000 / spacing), 16000 // spacing + 1) * spacing + offset; g = np.random.default_rng(1); return level * sum(np.sin(2 * np.pi * v * t + g.uniform(0, 6.28)) for v in f)


def saved(tmp_path, x, sr=SR, name="x.wav"): p = tmp_path / name; sf.write(p, x, sr, subtype="FLOAT"); return p


# ---------- made-up signals ----------
def test_plain_noise_is_clean(tmp_path):
    r = cli.scan(saved(tmp_path, noise())); assert r["comb"]["label"] == "none" and r["cutoff"] is None and ids(r) == {"comb_none", "short"}


@pytest.mark.parametrize("spacing,offset,label", [(150, 0, "encodec_family"), (400, 0, "encodec_family"), (200, 0, "suno_family"), (44100 / 256, 0, "upsampler_44k1"), (48000 / 1024, 0, "upsampler_48k"), (48000 / 512, 0, "upsampler_48k"), (60.06, 0, "hardware"), (120, 60, "hardware"), (277.18, 0, "unidentified")])
def test_comb_families(tmp_path, spacing, offset, label):
    x = noise(); c = cli.scan(saved(tmp_path, x + teeth(spacing, len(x), offset=offset)))["comb"]; assert c["label"] == label, c


def test_suno_not_suppressed_by_faint_50hz_subharmonics(tmp_path):
    """200 Hz with weak 50 Hz subharmonics must stay suno_family; equal 50 Hz hum must stay hardware."""
    x = noise()
    suno = x + teeth(200, len(x), level=.0025) + teeth(50, len(x), level=.0005)
    assert cli.scan(saved(tmp_path, suno, name="suno.wav"))["comb"]["label"] == "suno_family"
    hum = x + teeth(50, len(x), level=.002)
    assert cli.scan(saved(tmp_path, hum, name="hum50.wav"))["comb"]["label"] == "hardware"


def test_stereo_side_channel_comb_detected(tmp_path):
    """An opposite-polarity (L-R) decoder comb cancels in mono sum but is caught in the stereo side channel."""
    mid, amb = noise(seed=0), noise(seed=1) * .3; c_sig = teeth(48000 / 1024, len(mid), level=.002)
    stereo = np.stack([mid + amb + c_sig, mid - amb - c_sig], axis=1)
    c = cli.scan(saved(tmp_path, stereo, name="side.wav"))["comb"]
    assert c["label"] == "upsampler_48k" and c["channel"] == "side", c


@pytest.mark.parametrize("sr", [44100, 48000])
def test_time_stretching_is_not_a_decoder(tmp_path, sr):
    """Twice as dense as a stem separator's comb. In L-R alone at 48 kHz it is Udio's."""
    x = noise(sr=sr); t = teeth(sr / 2048, len(x), sr); c = cli.scan(saved(tmp_path, x + t, sr, name="s.wav"))["comb"]; assert c["label"] == "stretch" and c["spacing_hz"] == pytest.approx(sr / 2048), c
    q = noise(sr=sr, seed=1); c = cli.scan(saved(tmp_path, np.stack([x + q + t, x - q - t], 1), sr, name="side.wav"))["comb"]; assert c["label"] == ("upsampler_48k" if sr == 48000 else "none"), c


def test_held_chord_is_not_a_decoder(tmp_path):
    x = noise(); t = np.arange(len(x)) / SR; chord = sum(np.sin(2 * np.pi * f * k * t + k) / k for f in (110.0, 138.59, 164.81) for k in range(1, int(18000 // f) + 1)); r = cli.scan(saved(tmp_path, x + .03 * chord)); assert r["comb"]["label"] in ("unidentified", "none"), r["comb"]


def test_every_decoder_has_its_words():
    for l in D.LABELS.values(): assert "comb_" + l in F.texts() and l in (F.ASSETS / "report.js").read_text() and F.is_decoder(l)


def test_section_is_located(tmp_path):
    x = noise(60); a, b = 20 * SR, 40 * SR; x[a:b] += teeth(150, b - a, level=.003); r = cli.scan(saved(tmp_path, x)); s = F.spans(r["timeline"]); assert len(s) == 1 and 16 <= s[0][0] <= 24 and 36 <= s[0][1] <= 44, s


def test_loudness_and_peaks():
    t = np.arange(5 * 48000) / 48000; x = np.sin(2 * np.pi * 997 * t)[:, None].astype(np.float32); assert abs(D.loudness(x, 48000) + 3.01) < .05                       # the reference tone of ITU-R BS.1770
    q = (.5 * np.sin(2 * np.pi * 11025 * np.arange(SR) / SR + np.pi / 4)).astype(np.float32)[:, None]; assert abs(D.db(D.true_peak(q)) + 6.02) < .15 and D.db(np.abs(q).max()) < -8.9


def test_silence_and_clipping(tmp_path):
    x = noise(130); x[30 * SR:] = 0; r = cli.scan(saved(tmp_path, x)); assert "silence" in ids(r) and abs(r["silence"]["trail_s"] - 100) < .2
    y = np.clip(noise(20) * 8, -.9, .9); r = cli.scan(saved(tmp_path, y)); assert "clipping" in ids(r)


def test_edge_cases(tmp_path):
    assert cli.scan(saved(tmp_path, np.zeros(SR)))["comb"] is None                                       # digital silence
    assert cli.scan(saved(tmp_path, noise(.1)))["file"]["seconds"] == pytest.approx(.1)                   # shorter than one frame
    assert "rate_low" in ids(cli.scan(saved(tmp_path, noise(10, 16000), 16000)))
    assert cli.main(["scan", str(saved(tmp_path, np.zeros(0)))]) == 1
    (tmp_path / "broken.wav").write_bytes(b"not audio"); assert cli.main(["scan", str(tmp_path / "broken.wav")]) == 1


def test_mp3_cliff(tmp_path):
    if not shutil.which("ffmpeg"): pytest.skip("needs ffmpeg")
    p = saved(tmp_path, noise()); subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ar", "16000", "-ac", "1", "-q:a", "4", tmp_path / "x.mp3"], check=True); r = cli.scan(tmp_path / "x.mp3"); assert 7000 < r["cutoff"]["hz"] < 7700 and {"cutoff_low", "rate_low", "comb_untestable"} <= ids(r)


def test_reports(tmp_path):
    x = noise(); a = saved(tmp_path, x, name="dry.wav"); b = saved(tmp_path, x + teeth(150, len(x), level=.0006), name="wet<script>.wav")
    assert cli.main(["compare", str(a), str(b), "--json", str(tmp_path / "c.json"), "--html", str(tmp_path / "c.html")]) == 0; q = json.loads((tmp_path / "c.json").read_text()); assert q["added"]["comb"]["label"] == "encodec_family", q["added"]["comb"]
    assert cli.main(["scan", str(tmp_path), "--html", str(tmp_path / "s.html"), "--json", str(tmp_path / "s.json")]) == 0; s = (tmp_path / "s.html").read_text(); assert "wet<script>" not in s and "http://" not in s.replace("http://www.w3.org/2000/svg", "") and "https://" not in s and 'id="theme"' in s
    assert len(json.loads((tmp_path / "s.json").read_text())["results"]) == 2


def test_compare_silent_and_unequal_lengths(tmp_path):
    x = noise(16); a = saved(tmp_path, x, name="long.wav"); b = saved(tmp_path, x[: 8 * SR] + teeth(150, 8 * SR, level=.001), name="short.wav")
    q = cli.compare(a, b); assert q["added"]["comb"]["label"] == "encodec_family", q["added"]["comb"]
    z = saved(tmp_path, np.zeros(4 * SR, np.float32), name="silent.wav")
    qs = cli.compare(a, z); assert qs["added"] is None and "silent" in qs["summary"].lower()


def test_never_claims_ai():
    for id, t in F.texts().items(): assert "is AI-generated" not in str(t) and "neural amp" not in str(t), id


def test_appeal_has_words_for_every_finding():
    T = F.texts(); assert set(T["appeal"]["review"]) == {k for k, v in T.items() if isinstance(v, list)} and T["appeal"]["version"] == cli.__version__


def test_appeal_file(tmp_path, monkeypatch):
    x = noise(); p = saved(tmp_path, x + teeth(200, len(x)), name="my<script>song.wav"); monkeypatch.chdir(tmp_path); before = p.read_bytes(); assert cli.main(["appeal", str(p), "--json", "a.json"]) == 0 and p.read_bytes() == before
    s = (tmp_path / "my<script>song.appeal.html").read_text("utf-8"); q = json.loads((tmp_path / "a.json").read_text())["appeal"]; assert "my<script>" not in s and "https://" not in s and "http://" not in s.replace("http://www.w3.org/2000/svg", "")
    assert q["sha256"] == hashlib.sha256(before).hexdigest() and q["explained"] is None and "comb_suno_family" in ids(q["result"])
    assert cli.main(["appeal", str(tmp_path / "missing.wav")]) == 1
    with pytest.raises(SystemExit): cli.main(["appeal", str(p), "--stems", str(tmp_path)])


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_appeal_letter_hides_nothing(tmp_path):
    """The part that gets printed names every finding, also the ones against the song. Fields and evidence start out empty, so nothing is claimed for the sender."""
    T = F.texts(); made = [dict(id=k, level=v[0], title="T:" + k, text="") for k, v in T.items() if isinstance(v, list)]; q = dict(made="2026-12-30", sha256="ab" * 32, result=dict(file=dict(name="x.wav", seconds=61, sample_rate=44100, channels=2, format="WAV"), findings=made))
    q["explained"] = dict(detectors=[dict(name="D1", score=.9, flagged=True, bands=dict(clear=True, top=["1-2 Hz"])), dict(name="D2", score=.1, flagged=False)])
    js = """const E = tag => ({ tag, a: {}, kids: [], style: {}, classList: { add() {}, remove() {}, toggle() {}, contains: () => true }, setAttribute(k, v) { this.a[k] = String(v); }, append(...c) { this.kids.push(...c); }, addEventListener() {} });
global.document = { createElement: E, createElementNS: (n, t) => E(t) }; global.addEventListener = () => {}; global.window = {}; require("./web/report.js"); const q = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")), T = require("./web/texts.js").appeal, el = window.WhyFlagged.renderAppeal(E("div"), q, T);
const off = new Set(["hint", "notes"]), walk = e => typeof e === "string" ? e : off.has(e.a.class) || / ?empty/.test(e.a.class || "") || e.tag === "button" ? "" : e.kids.map(walk).join(" "); console.log(walk(el));"""
    (tmp_path / "q.json").write_text(json.dumps(q)); out = subprocess.run(["node", "-e", js, str(tmp_path / "q.json")], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for f in made: assert f["title"] in out and T["appeal"]["review"][f["id"]] in out, f["id"]
    for w in ("ab" * 32, "30 December 2026", "D1: 0.90, flagged", "1-2 Hz", "D2: 0.10", T["appeal"]["limits"]): assert w in out, w
    for w in (T["appeal"]["account"][0], T["appeal"]["items"][0][0], T["appeal"]["before"]): assert w not in out, w


def test_assets_match_web():
    for n in ("texts.js", "report.js", "styles.css"): assert (ROOT / "web" / n).read_bytes() == (F.ASSETS / n).read_bytes(), f"copy web/{n} to whyflagged/assets/"


# ---------- the browser version gives the same numbers ----------
@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("sr,spacing", [(44100, 150), (48000, 150), (48000, 200), (44100, 400), (48000, 48000 / 1024), (24000, 150), (44100, 44100 / 2048), (48000, 48000 / 2048), (44100, 25)])
def test_javascript_agrees(tmp_path, sr, spacing):
    x = noise(13, sr); x = np.stack([x + (teeth(spacing, len(x), sr, .0015) if sr > 24000 else 0), x * .8], 1).astype("<f4"); x[: sr // 2] = 0; (tmp_path / "x.f32").write_bytes(x.tobytes())
    j = json.loads(subprocess.run(["node", ROOT / "tests/measure.js", tmp_path / "x.f32", "2", str(sr)], capture_output=True, text=True, check=True).stdout); m = D.summarise(D.measure(x, sr)); file = dict(name="x", seconds=len(x) / sr, sample_rate=sr, channels=2)
    for part in ("level", "silence"):
        for k, v in m[part].items(): assert j[part][k] == pytest.approx(v, abs=.002), k
    assert (j["cutoff"] is None) == (m["cutoff"] is None) and (j["comb"] is None) == (m["comb"] is None); assert [(f["id"], f["title"], f["text"]) for f in j["findings"]] == [(f["id"], f["title"], f["text"]) for f in F.findings(m, file)]
    if m["comb"]:
        for k, v in m["comb"].items(): assert j["comb"][k] == (v if isinstance(v, str) else pytest.approx(v, abs=.1)), k
        for a, b in zip(j["timeline"]["rows"], m["timeline"]["rows"]): assert a["label"] == b["label"]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_javascript_side_comb_and_header_rate(tmp_path):
    mid, amb = noise(13, 48000, seed=0), noise(13, 48000, seed=1) * .3; t = teeth(48000 / 1024, len(mid), 48000, .002); st = np.stack([mid + amb + t, mid - amb - t], 1).astype("<f4"); (tmp_path / "s.f32").write_bytes(st.tobytes())
    j = json.loads(subprocess.run(["node", ROOT / "tests/measure.js", tmp_path / "s.f32", "2", "48000"], capture_output=True, text=True, check=True).stdout); m = D.summarise(D.measure(st, 48000))
    assert j["comb"]["label"] == "upsampler_48k" and j["comb"]["channel"] == "side" and m["comb"]["label"] == "upsampler_48k" and m["comb"]["channel"] == "side"
    # Browser compare() parity check in Node
    a = noise(10, SR, seed=2).astype("<f4"); b = (a[: 6 * SR] + teeth(150, 6 * SR, SR, .001)).astype("<f4")
    (tmp_path / "a.f32").write_bytes(a.tobytes()); (tmp_path / "b.f32").write_bytes(b.tobytes())
    cmp_js = json.loads(subprocess.run(["node", "-e", f'const fs=require("fs"),F=require("./web/forensics.js");const rd=p=>{{const b=fs.readFileSync(p);return new Float32Array(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));}};const a=rd({json.dumps(str(tmp_path / "a.f32"))}),b=rd({json.dumps(str(tmp_path / "b.f32"))});F.compare([a],44100,{{name:"a",seconds:10,sample_rate:44100,channels:1,format:"WAV"}},[b],44100,{{name:"b",seconds:6,sample_rate:44100,channels:1,format:"WAV"}}).then(r=>console.log(JSON.stringify(r)));'], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert cmp_js["added"]["comb"]["label"] == "encodec_family"
    if shutil.which("ffmpeg"):
        for ext, args, sr in (("m4a", ["-c:a", "aac"], 48000), ("m4a", ["-c:a", "alac"], 96000), ("aiff", [], 48000)):
            p = tmp_path / f"t_{sr}.{ext}"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sr}:duration=1", *args, str(p)], check=True)
            got = int(subprocess.run(["node", "-e", f'const fs=require("fs"),F=require("./web/forensics.js"),b=fs.readFileSync({json.dumps(str(p))});console.log(F.headerRate(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)));'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip())
            assert got == sr, (p.name, got)


# ---------- real files ----------
def real(kind):
    d = ROOT / "data"; found = {"human": sorted((d / "musdb").glob("*/mixture.wav")) or sorted((d / "stage_b/voice").glob("*/rest.wav")), "hum": sorted((d / "final/di").glob("12.wav")), "separated": sorted((d / "final_demucs").glob("*/sep_vocals.wav"))[3:4], "encodec": sorted((d / "final/codec_encodec").glob("12.wav")), "suno": sorted((d / "stage_d/suno_check/fresh").glob("v5__*.mp3")), "udio": sorted((d / "stage_d/modern_gen/udio_modern").glob("*.mp3"))}[kind]
    if not found: pytest.skip("study data not here")
    return cli.scan(found[0])["comb"]


@pytest.mark.parametrize("kind,label", [("human", "none"), ("hum", "hardware"), ("separated", "upsampler_44k1"), ("encodec", "encodec_family"), ("suno", "suno_family"), ("udio", "upsampler_48k")])
def test_real_files(kind, label): assert real(kind)["label"] == label
