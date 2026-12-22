"""Confirmation run on new pairs (see the last section of COMPOSITION_PROTOCOL.md).   python src/composition_confirm.py generate|score"""
import sys, json, pathlib, tempfile, functools, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, soundfile as sf, soxr
from scipy.signal import lfilter, fftconvolve
from sklearn.metrics import roc_auc_score
import night_composition as C, material as M

OLD, NEW, R = C.OUT / "pairs.json", C.OUT / "pairs_confirm.json", C.ROOT / "results"
BP_SR = 22050


def generate():
    old = {p["file"] for p in json.loads(OLD.read_text())}; order = [f.stem for f in C.files("f", 3000)]; last = max(order.index(k) for k in old)
    C.generate(out=NEW, skip=set(order[: last + 1])); assert not old & {p["file"] for p in json.loads(NEW.read_text())}


def clean(notes):
    """The parser's own rule for one instrument: a repeated note-on replaces the open one, the next note-off closes it. Then cut at 20 s."""
    ev = sorted([(round(s, 2), 1, p) for s, e, p in notes] + [(round(max(e, s + .01), 2), 0, p) for s, e, p in notes]); on, out = {}, []
    for t, k, p in ev:
        if k: on[p] = t
        elif p in on and t > on[p]: out.append((on.pop(p), min(t, C.TOTAL), p))
    return sorted(x for x in out if x[0] < C.TOTAL)


def play(notes, rng, lo, hi, transcribe):
    """Loose timing, and optionally missed and octave-shifted notes. Onsets stay inside [lo, hi)."""
    shift, out = {}, []
    for s, e, p in notes:
        if transcribe and rng.random() < .10: continue
        if transcribe and rng.random() < .05: p = p + 12 if p < 64 else p - 12
        t = float(np.clip(s + shift.setdefault(round(s, 2), rng.normal(0, .02)) + rng.normal(0, .005), lo, hi - .01)); out.append((t, t + max(.02, (e - s) * np.exp(rng.normal(0, .2))), p))
    return clean(out)


@functools.lru_cache(None)
def _bp_tools():
    import basic_pitch
    from basic_pitch.inference import Model
    onnx_path = next(pathlib.Path(basic_pitch.__file__).parent.rglob("*.onnx"))
    ir22 = soxr.resample(M._ir(), 48000, BP_SR, quality="HQ")
    ir22 = ir22 / np.sqrt((ir22 ** 2).sum())
    return Model(onnx_path), ir22


def synth_and_transcribe(prompt_notes, cont_notes, seed):
    """Render plucked-string electric guitar audio (Karplus-Strong + 4x12 cab IR) and transcribe back to MIDI with Spotify Basic Pitch."""
    from basic_pitch.inference import predict
    bp_model, ir22 = _bp_tools()
    rng = np.random.default_rng(seed)
    total_samp = int((C.TOTAL + 0.5) * BP_SR)
    out = np.zeros(total_samp, np.float32)
    for s, e, p in list(prompt_notes) + list(cont_notes):
        f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
        delay = max(2, int(round(BP_SR / f0)))
        n_samp = max(delay + 2, int((e - s + 0.12) * BP_SR))
        burst = np.convolve(rng.uniform(-1.0, 1.0, delay), [0.2, 0.6, 0.2], mode="same").astype(np.float32)
        # Pluck position comb filter (~1/5 string length) to suppress realistic guitar harmonic nodes
        p_comb = max(1, delay // 5)
        if p_comb < len(burst):
            burst[p_comb:] -= 0.5 * burst[:-p_comb]
        x = np.zeros(n_samp, np.float32); x[:delay] = burst
        decay = 0.9965 if p < 64 else 0.9945
        a = np.zeros(delay + 1, np.float64); a[0] = 1.0; a[delay - 1] = -0.5 * decay; a[delay] = -0.5 * decay
        buf = lfilter([1.0], a, x).astype(np.float32)
        rel = max(1, int((e - s) * BP_SR))
        if rel < n_samp:
            buf[rel:] *= np.exp(-np.linspace(0, 8, n_samp - rel)).astype(np.float32)
        i0 = max(0, int(round(s * BP_SR)))
        n_add = min(n_samp, total_samp - i0)
        if n_add > 0:
            out[i0: i0 + n_add] += buf[:n_add]
    out = fftconvolve(out, ir22)[:int(C.TOTAL * BP_SR)].astype(np.float32)
    peak = float(np.abs(out).max())
    if peak > 1e-6:
        out = (out / peak * 0.85).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, out, BP_SR)
        _, _, note_events = predict(f.name, bp_model, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=50)
    tr_all = clean([(float(s), float(e), int(p)) for s, e, p, *_ in note_events if 28 <= int(p) <= 96])
    tr_prompt = [n for n in tr_all if n[0] < C.PROMPT] or list(prompt_notes)[:1]
    tr_cont = [n for n in tr_all if n[0] >= C.PROMPT] or [(C.PROMPT + 0.1, C.PROMPT + 0.5, 60)]
    return tr_prompt, tr_cont


def score():
    import torch, pickle
    from transformers import AutoModelForCausalLM
    ref = pickle.load(open(C.OUT / "reference.pkl", "rb")); cut = json.loads((C.OUT / "cutoff.json").read_text())["cutoff"]; items = []
    for s_idx, (name, f) in enumerate((("earlier", OLD), ("new", NEW))):
        pairs = json.loads(f.read_text())
        for k, p in enumerate(pairs):
            for w_idx, who in enumerate(("human", "ai")):
                a, b = clean(p["prompt"]), clean(p[who]); common = C.commonness(b, ref)      # commonness of the part as written, in every condition
                a_pl = play(a, np.random.default_rng([C.SEED, k, 1]), 0, C.PROMPT, False)
                b_pl = play(b, np.random.default_rng([C.SEED, k, 1, who == "ai"]), C.PROMPT, C.TOTAL, False)
                a_tr = play(a, np.random.default_rng([C.SEED, k, 2]), 0, C.PROMPT, True)
                b_tr = play(b, np.random.default_rng([C.SEED, k, 2, who == "ai"]), C.PROMPT, C.TOTAL, True)
                a_bp, b_bp = synth_and_transcribe(a_pl, b_pl, [C.SEED, s_idx, k, w_idx])
                for cond, q in (("score", (a, b)), ("played", (a_pl, b_pl)), ("transcribed", (a_tr, b_tr)), ("basic_pitch", (a_bp, b_bp))):
                    items.append(dict(set=name, pair=k, who=who, cond=cond, commonness=common, notes=len(q[1]), q=q, prog=p["program"]))
            if (k + 1) % 30 == 0:
                print(f"prep+basic_pitch {name} {k + 1}/{len(pairs)}", flush=True)
    for name, repo in (("self", "small"), ("other", "medium")):
        m = AutoModelForCausalLM.from_pretrained(f"stanford-crfm/music-{repo}-800k").to("mps").eval()
        for x in items: v = C.ll(m, list(x["q"][0]), list(x["q"][1]), x["prog"]); x.update({f"{k}_{name}": v[k] for k in ("ll", "ll_time", "ll_dur", "ll_note")})
        del m
    d = pd.DataFrame(items).drop(columns=["q", "prog"]); d["ratio"] = d.ll_self - d.ll_other; d["outsider"] = -d.ll_note_other; d["ratio_pitch"] = d.ll_note_self - d.ll_note_other
    d.to_csv(R / "composition_confirm_scores.csv", index=False); rng = np.random.default_rng(C.SEED); out = []
    for (st, cond), g in d.groupby(["set", "cond"], sort=False):
        for sub, q in (("all", g), ("distinctive", g[g.commonness < cut]), ("common", g[g.commonness >= cut])):
            y, ids = (q.who == "ai").values, q.pair.values; where = {i: np.flatnonzero(ids == i) for i in np.unique(ids)}; keys = np.array(list(where))
            boots = [np.concatenate([where[i] for i in rng.choice(keys, len(keys))]) for _ in range(2000)]
            for s in ("ratio", "outsider", "ratio_pitch"):
                v = q[s].values; b = [roc_auc_score(y[i], v[i]) for i in boots if len(set(y[i])) == 2]
                out.append(dict(set=st, cond=cond, subset=sub, score=s, n_human=int((~y).sum()), n_ai=int(y.sum()), auc=roc_auc_score(y, v), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), caught_at_10=float((v[y] > np.quantile(v[~y], .9)).mean())))
    o = pd.DataFrame(out); o.to_csv(R / "composition_confirm.csv", index=False); print(o.to_string(index=False, float_format="%.3f")); print("confirm DONE", flush=True)


if __name__ == "__main__": {"generate": generate, "score": score}[sys.argv[1]]()
