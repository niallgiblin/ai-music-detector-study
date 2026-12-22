"""Score the Stage B sets (STAGE_B_PROTOCOL.md) in parts that can run at different times.

    python src/stage_b_score.py cpu <set>...     build the audio, spectral detectors and comb attribution; keeps 16 kHz copies in data/stage_b/cache
    python src/stage_b_score.py spec <set>...    SpecTTTra on those copies
    python src/stage_b_score.py ast <set>...     the 60 s transformer on those copies
Sets: controls120 controls30 lstm lstm_mix sep voice dsp gset. Writes results/stage_b/<set>_{cpu,spec,ast}.csv and data/fp/stage_b_<set>.npz
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, hashlib, functools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soundfile as sf, soxr
from scipy import ndimage, signal
import material as M, detectors as D, stage_b_material as S

OUT = M.ROOT / "results" / "stage_b"; CACHE = S.B / "cache"; WORKERS = int(os.environ.get("WORKERS", 4)); SR = M.SR
rd = lambda p: sf.read(p, dtype="float32")[0]


# ---------- lofcz/ai-music-detector: own implementation of its published preprocessing (extract_fakeprints.py) ----------
@functools.lru_cache(1)
def _lofcz():
    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file
    w = load_file(hf_hub_download("lofcz/ai-music-detector", "model.safetensors", local_files_only=True)); return w["weights"].ravel().astype(np.float64), float(w["bias"][0])


def lofcz(x16):
    """8192-point spectra with half overlap, mean of dB, minus a 10-bin moving minimum, capped at 5 dB, 1-8 kHz."""
    w = signal.get_window("hann", 8192); x = np.pad(np.asarray(x16, np.float64), 4096, mode="reflect"); n = 1 + (len(x) - 8192) // 4096
    P = np.mean([10 * np.log10(np.clip(np.abs(np.fft.rfft(x[i * 4096: i * 4096 + 8192] * w)) ** 2, 1e-10, 1e6)) for i in range(n)], axis=0)
    f = np.linspace(0, 8000, 4097); c = P[(f >= 1000) & (f <= 8000)]; r = np.clip(c - np.clip(ndimage.minimum_filter1d(c, 10, mode="nearest"), -45, None), 0, 5); a, b = _lofcz()
    return float(1 / (1 + np.exp(-np.clip((r / (r.max() + 1e-6)) @ a + b, -500, 500))))


# ---------- what is in each set ----------
def jobs(which):
    n = len(M.medley_plan())
    if which in ("controls120", "controls30"):
        k = "song" if which == "controls120" else "excerpt"
        for f in sorted((M.DATA / "sonics/test").glob("*.mp3")): yield dict(cond="ai_sonics", item=f.stem), (k, str(f))
        for f in sorted((M.DATA / "fma/test").glob("*.mp3")): yield dict(cond="human_fma", item=f.stem), (k, str(f))
        for g in M.songs(): yield dict(cond="human_musdb", item=g), ("backing" if k == "song" else "backing30", g)
    elif which == "lstm":
        for t in M.TONES:
            for i in range(1, 241): yield dict(cond=f"conv_{t}", item=i), ("wav", str(M.DATA / "final" / f"conv_{t}" / f"{i}.wav")); yield dict(cond=f"lstm_{t}", item=i), ("wav", str(S.B / "final" / f"lstm_{t}" / f"{i}.wav"))
    elif which == "lstm_mix":
        for j, g in list(enumerate(M.songs())) + list(enumerate(M.songs("musdb_train"), 50)):
            for c in ("conv_crunch", "lstm_crunch"): yield dict(cond=c, item=g, medley=j % n), ("lstm_mix", g, c, j % n)
    elif which == "dsp":
        for g in M.songs() + M.songs("musdb_train"):
            for c in S.DSP: yield dict(cond=c, item=g), ("dsp", g, c)
    elif which == "sep":
        for g in M.songs():
            for part in ("vocals", "novocals"):
                for c in ("true", "htdemucs", "roformer"): yield dict(cond=f"{c}_{part}", item=g), ("sep", g, c, part)
    elif which == "voice":
        for g in M.songs():
            for c in ("true", "bigvgan", "seedvc"):
                for mix in (0, 1): yield dict(cond=f"{c}_{'mix' if mix else 'vocal'}", item=g), ("voice", g, c, mix)
    elif which == "gset":
        for f in sorted((S.B / "guitarset/di").glob("*_solo_mix.wav")):
            for c in ("conv", "nam", "lstm"): yield dict(cond=c, item=f.stem), ("gset", f.stem, c)


def build(j):
    k, a = j[0], j[1:]
    if k in ("song", "excerpt"):
        import score as SC
        return SC.load_song(a[0], 120 if k == "song" else 30)[0]
    if k == "backing": return M.backing(a[0])
    if k == "backing30": return M.normalise(M.backing(a[0])[45 * SR: 75 * SR])
    if k == "wav": return M.normalise(rd(a[0]))
    if k == "lstm_mix": return S.lstm_mix(*a)
    if k == "dsp": return S.dsp(*a)
    home = S.B / "voice" / a[0] if k in ("sep", "voice") else None
    if k == "sep":
        g, c, part = a; i = start()[g]
        if c == "roformer": return M.normalise(rd(S.B / "sep" / g / f"{part}.wav"))
        if c == "true": return M.normalise(rd(home / ("vocals.wav" if part == "vocals" else "rest.wav")))
        return M.normalise(rd(M.DATA / "final_demucs" / g / f"sep_{part}.wav")[i: i + 30 * SR])
    if k == "voice":
        g, c, mix = a; v = rd(home / "vocals.wav"); w = v
        if c != "true": w = rd(home / f"{c}.wav"); w = np.pad(w, (0, max(0, len(v) - len(w))))[: len(v)]; w = S.rms_match(w, v)
        return M.normalise(w + rd(home / "rest.wav")) if mix else M.normalise(w)
    if k == "gset":
        s, c = a; R = S.B / "guitarset/raw"; solo, comp = S.finish(rd(R / f"{s}__{c}_crunch.wav")), S.finish(rd(R / f"{s.replace('_solo_', '_comp_')}__conv_clean.wav")); m = min(len(solo), len(comp)); return M.normalise(solo[:m] + comp[:m])


@functools.lru_cache(1)
def start():
    import json
    return json.loads((S.B / "voice/start.json").read_text())


loop = lambda x, n: np.tile(x, int(np.ceil(n / len(x))))[:n] if len(x) < n else x
key = lambda which, info: CACHE / which / (hashlib.md5(f"{info['cond']}|{info['item']}".encode()).hexdigest() + ".npz")


def cpu(a):
    import cepstral as C, attribution as T
    which, info, j = a
    try: x = build(j)
    except Exception as e: return dict(info, error=f"{type(e).__name__}: {e}"), None
    x16 = soxr.resample(x, SR, 16000, quality="VHQ"); m16 = D.to_sonics_format(x)[0]; f44, ax = D.fingerprint(x, *D.BANDS["fourier_codec"]); f16 = D.fingerprint(m16, *D.BANDS["fourier_sonics"])[0]; t = T.attribute(f44, ax)
    r = dict(info, seconds=len(x) / SR, fourier_codec=D.fourier_score("fourier_codec", f44), fourier_sonics=D.fourier_score("fourier_sonics", f16), cepstral_codec=C.cepstral_score_fp("cepstral_codec", f44)[0], lofcz=lofcz(x16), lofcz_mp3=lofcz(m16),
             comb=t["label"], comb_hz=t["spacing_hz"], comb_detail=t["detail"], z_decoder=t["z_decoder"], z_hardware=t["z_hardware"], z_other=t["z_other"])
    p = key(which, info); p.parent.mkdir(parents=True, exist_ok=True); q = lambda y: np.clip(np.round(y * 16384), -32768, 32767).astype(np.int16); m = len(x16); n60 = 60 * 16000; i = max(0, (m - n60) // 2)
    np.savez(p, m16=q(m16), x60=q(loop(x16, n60)[i: i + n60])); return r, f44


def run_cpu(which):
    t = time.time(); J = [(which, i, j) for i, j in jobs(which)]
    with ProcessPoolExecutor(WORKERS) as ex: R = list(ex.map(cpu, J, chunksize=2))
    bad = [r for r, _ in R if "error" in r]; ok = [(r, f) for r, f in R if "error" not in r]
    for b in bad[:5]: print("SKIP", b)
    pd.DataFrame([r for r, _ in ok]).to_csv(OUT / f"{which}_cpu.csv", index=False); np.savez(M.DATA / "fp" / f"stage_b_{which}.npz", X=np.stack([f for _, f in ok])); print(f"{which} cpu DONE {len(ok)} rows, {len(bad)} failed, {time.time() - t:.0f}s", flush=True)


@functools.lru_cache(1)
def _ast():
    from transformers import ASTForAudioClassification, ASTFeatureExtractor
    m = ASTForAudioClassification.from_pretrained("AI-Music-Detection/ai_music_detection_large_60s", local_files_only=True).to("mps").half().eval()                    # half precision: same scores to 5 decimals, twice as fast
    return m, ASTFeatureExtractor(max_length=6000, mean=-4.855465888977051, std=3.2848217487335205)          # normalisation from the authors' training notebook


def ast60(x60):
    import torch
    m, f = _ast(); z = f([x60], sampling_rate=16000, return_tensors="pt")["input_values"]
    with torch.no_grad(): return float(m(z.to("mps", torch.float16)).logits.float().softmax(-1)[0, m.config.label2id["ai_generated"]].cpu())


def run_spec(which):
    """SpecTTTra. Same scores on CPU and GPU to three decimals, so DEV=cpu lets it run beside the renderers."""
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", 2))); dev = os.environ.get("DEV", "cpu"); t = time.time(); rows = []
    for k, (info, _) in enumerate(jobs(which)):
        p = key(which, info)
        if not p.exists(): continue
        m = np.load(p)["m16"].astype(np.float32) / 16384; r = dict(info)
        for n in ("spec_a5", "spec_g5"): r[n + "_mean"] = float(D.spec_scores(n, loop(m, 80000), dev).mean())
        if which != "lstm":                                                              # single clips are too short for the 120 s models
            for n in ("spec_a120", "spec_g120"): r[n] = float(D.spec_scores(n, loop(m, 1920000), dev)[0])
        rows.append(r)
        if (k + 1) % 100 == 0: print(which, "spec", k + 1, f"{time.time() - t:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{which}_spec.csv", index=False); print(f"{which} spec DONE {len(rows)} rows {time.time() - t:.0f}s", flush=True)


def run_ast(which):
    """The 60 s transformer, 2-5 s a clip on the GPU. AST_EVERY=2 scores every second item of each condition."""
    t = time.time(); rows = []; seen = {}; every = int(os.environ.get("AST_EVERY", 1))
    for info, _ in jobs(which):
        c = seen[info["cond"]] = seen.get(info["cond"], -1) + 1; p = key(which, info)
        if c % every or not p.exists(): continue
        rows.append(dict(info, ast60=ast60(np.load(p)["x60"].astype(np.float32) / 16384)))
        if len(rows) % 50 == 0: print(which, "ast", len(rows), f"{time.time() - t:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{which}_ast.csv", index=False); print(f"{which} ast DONE {len(rows)} rows {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for w in sys.argv[2:]: dict(cpu=run_cpu, spec=run_spec, ast=run_ast)[sys.argv[1]](w)
