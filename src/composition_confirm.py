"""Confirmation run on new pairs (see the last section of COMPOSITION_PROTOCOL.md).   python src/composition_confirm.py generate|score"""
import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import night_composition as C

OLD, NEW, R = C.OUT / "pairs.json", C.OUT / "pairs_confirm.json", C.ROOT / "results"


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


def score():
    import torch, pickle
    from transformers import AutoModelForCausalLM
    ref = pickle.load(open(C.OUT / "reference.pkl", "rb")); cut = json.loads((C.OUT / "cutoff.json").read_text())["cutoff"]; items = []
    for name, f in (("earlier", OLD), ("new", NEW)):
        for k, p in enumerate(json.loads(f.read_text())):
            for who in ("human", "ai"):
                a, b = clean(p["prompt"]), clean(p[who]); common = C.commonness(b, ref)      # commonness of the part as written, in every condition
                for c, cond in enumerate(("score", "played", "transcribed")):
                    if c: r = np.random.default_rng([C.SEED, k, c]); q = play(a, r, 0, C.PROMPT, c == 2), play(b, np.random.default_rng([C.SEED, k, c, who == "ai"]), C.PROMPT, C.TOTAL, c == 2)
                    else: q = a, b
                    items.append(dict(set=name, pair=k, who=who, cond=cond, commonness=common, notes=len(q[1]), q=q, prog=p["program"]))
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
