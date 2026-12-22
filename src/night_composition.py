"""Composition pre-check (see COMPOSITION_PROTOCOL.md).   python src/night_composition.py corpus|generate|score"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json, random, pathlib, collections, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, mido

ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "data" / "composition"; OUT.mkdir(parents=True, exist_ok=True)
LAKH = pathlib.Path("/Users/ng/projects/fuzzyband/training/data/lakh/lmd_matched"); SEED = 20261221
MIN_FILES, PROMPT, TOTAL, N = 20, 5.0, 20.0, 120


def guitar(path):
    """Notes (start, end, pitch) of the busiest guitar track, first 200 s."""
    mid = mido.MidiFile(path, clip=True); prog, on, notes, t = {}, {}, collections.defaultdict(list), 0.0
    for m in mid:
        t += m.time
        if t > 200: break
        if m.type == "program_change": prog[m.channel] = m.program
        elif m.type in ("note_on", "note_off") and m.channel != 9 and 24 <= prog.get(m.channel, 0) <= 31:
            k = (m.channel, prog[m.channel], m.note)
            if m.type == "note_on" and m.velocity > 0: on[k] = t
            elif k in on: s = on.pop(k); notes[k[:2]].append((s, min(t, s + 9.9), m.note))
    if not notes: return None
    (ch, pr), n = max(notes.items(), key=lambda x: len(x[1])); return pr, sorted(n)


def patterns(notes):
    """4-note patterns of the top line, and chord changes, both independent of key."""
    groups = []
    for s, e, p in notes:
        if groups and s - groups[-1][0] < 0.04: groups[-1][1].append(p)
        else: groups.append((s, [p]))
    top = [max(g[1]) for g in groups]; steps = np.diff(top)
    grams = {tuple(int(x) for x in steps[i:i + 3]) for i in range(len(steps) - 2)}
    ch = [frozenset(q % 12 for q in g[1]) for g in groups if len(set(q % 12 for q in g[1])) >= 3]; changes = set()
    for a, b in zip(ch, ch[1:]):
        if a != b: r = min(a); changes.add((tuple(sorted((x - r) % 12 for x in a)), tuple(sorted((x - r) % 12 for x in b))))
    return grams, changes


def _pat(path):
    try:
        g = guitar(path); return patterns(g[1]) if g and len(g[1]) >= 30 else None
    except Exception: return None


def files(hashes, n):
    seen = {p.stem: p for p in LAKH.rglob("*.mid") if p.stem[0] in hashes}; f = [seen[k] for k in sorted(seen)]
    random.Random(SEED).shuffle(f); return f[:n]


def commonness(notes, ref):
    g, c = patterns(notes); s = [np.mean([ref["g"].get(x, 0) >= MIN_FILES for x in g])] if g else []
    if c: s.append(np.mean([ref["c"].get(x, 0) >= MIN_FILES for x in c]))
    return float(np.mean(s)) if s else np.nan


def excerpt(notes):
    """A 20 s stretch with enough notes on both sides of the 5 s mark."""
    for t0 in np.arange(notes[0][0], max(notes[0][0] + .1, notes[-1][0] - TOTAL), 5.0):
        w = [(s - t0, min(e - t0, TOTAL), p) for s, e, p in notes if t0 <= s < t0 + TOTAL]
        if sum(s < PROMPT for s, _, _ in w) >= 8 and sum(s >= PROMPT for s, _, _ in w) >= 24: return w
    return None


def corpus():
    import pickle
    g, c, n = collections.Counter(), collections.Counter(), 0
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(_pat, files("0123456789abcd", 6000), chunksize=20):
            if r: g.update(r[0]); c.update(r[1]); n += 1
    ref = dict(g=dict(g), c=dict(c), n=n); pickle.dump(ref, open(OUT / "reference.pkl", "wb")); vals = []
    for p in files("e", 1500):
        try:
            q = guitar(p); w = excerpt(q[1]) if q and len(q[1]) >= 40 else None
            if w: vals.append(commonness([x for x in w if x[0] >= PROMPT], ref))
        except Exception: pass
        if len(vals) >= 400: break
    cut = float(np.nanmedian(vals)); (OUT / "cutoff.json").write_text(json.dumps(dict(cutoff=cut, reference_files=n, cutoff_parts=len(vals), quartiles=list(np.nanpercentile(vals, [25, 75])))))
    print("corpus DONE", (OUT / "cutoff.json").read_text(), flush=True)


def to_events(notes, prog):
    from anticipation.vocab import TIME_OFFSET, DUR_OFFSET, NOTE_OFFSET
    out = []
    for s, e, p in sorted(notes): out += [TIME_OFFSET + round(s * 100), DUR_OFFSET + max(1, min(999, round((e - s) * 100))), NOTE_OFFSET + 128 * prog + p]
    return out


def from_events(ev):
    from anticipation.vocab import TIME_OFFSET, DUR_OFFSET, NOTE_OFFSET
    return [((ev[i] - TIME_OFFSET) / 100, (ev[i] - TIME_OFFSET + ev[i + 1] - DUR_OFFSET) / 100, (ev[i + 2] - NOTE_OFFSET) % 128, (ev[i + 2] - NOTE_OFFSET) // 128) for i in range(0, len(ev), 3)]


class Cached:
    """Wraps the model so that a call whose tokens extend the previous call only computes the new ones. Same logits, faster."""
    def __init__(self, m): self.m, self.device, self.ids, self.past = m, m.device, [], None

    def __call__(self, x):
        import torch
        ids = x[0].tolist(); n = len(self.ids)
        if self.past is None or len(ids) <= n or ids[:n] != self.ids: self.past, n = None, 0
        out = self.m(torch.tensor([ids[n:]], device=self.device), past_key_values=self.past, use_cache=True); self.ids, self.past = ids, out.past_key_values
        return out


def generate(cached=True, n_pairs=N, out=None, skip=()):
    import torch
    from transformers import AutoModelForCausalLM
    from anticipation import sample as S
    from anticipation.vocab import NOTE_OFFSET, REST
    m = AutoModelForCausalLM.from_pretrained("stanford-crfm/music-small-800k").to("mps").eval(); state = {}; keep = S.instr_logits; m = Cached(m) if cached else m

    def one_instrument(logits, history):                              # allow only the prompt's instrument
        logits = keep(logits, history); a = NOTE_OFFSET + 128 * state["p"]; mask = torch.ones(len(logits), dtype=torch.bool, device=logits.device)
        mask[a: a + 128] = False; mask[: NOTE_OFFSET] = False; mask[REST] = False; return logits.masked_fill(mask, -float("inf"))
    S.instr_logits = one_instrument; done = out or OUT / "pairs.json"; dropped = 0; pairs = json.loads(done.read_text()) if done.exists() else []; used = {p["file"] for p in pairs}
    for f in files("f", 3000):
        if len(pairs) >= n_pairs: break
        if f.stem in used or f.stem in skip: continue
        try: g = guitar(f); w = excerpt(g[1]) if g and len(g[1]) >= 40 else None
        except Exception: continue
        if not w: continue
        pr = g[0]; state["p"] = pr; prompt = [x for x in w if x[0] < PROMPT]; torch.manual_seed(len(pairs))
        with torch.no_grad(): ev = S.generate(m, PROMPT, TOTAL, inputs=to_events(prompt, pr), top_p=0.98)
        ai = [x[:3] for x in from_events(ev) if x[0] >= PROMPT and x[3] == pr]
        if len(ai) < 24: dropped += 1; print("dropped, AI notes:", len(ai), flush=True); continue
        pairs.append(dict(file=f.stem, program=pr, prompt=prompt, human=[x for x in w if x[0] >= PROMPT], ai=ai)); done.write_text(json.dumps(pairs))
        if len(pairs) % 10 == 0: print(f"composition {len(pairs)}/{N}", flush=True)
    S.instr_logits = keep; print("generate DONE", len(pairs), "dropped", dropped, flush=True)


def ll(m, prompt, cont, prog):
    """Mean log-likelihood per event of the continuation, split by token type, framed as in training: rests in gaps, time from the first event.
    Uses a sliding 1023-token window when sequences exceed GPT-2's 1024-token context, so denser AI parts are never tail-truncated.
    """
    import torch
    from anticipation import ops
    from anticipation.vocab import AUTOREGRESS
    ev = ops.pad(ops.sort(to_events(prompt + cont, prog)), round(TOTAL * 100)); first = sum(t < PROMPT * 100 for t in ev[::3]); off = ops.min_time(ev, seconds=False)
    ev[::3] = [t - off for t in ev[::3]]; full = len(ev); n_ev = full // 3
    all_lp = np.zeros((n_ev, 3), np.float32)
    # First window covers up to 341 events (1023 tokens); slide by 170 events (510 tokens) with 171-event context if longer.
    covered = 0
    while covered < n_ev:
        start_ev = 0 if covered == 0 else max(0, covered - 171)
        end_ev = min(n_ev, start_ev + 341)
        sub = list(ev[3 * start_ev: 3 * end_ev])
        sub_off = sub[0]
        sub[::3] = [t - sub_off for t in sub[::3]]
        ids = torch.tensor([[AUTOREGRESS] + sub], device="mps")
        with torch.no_grad():
            lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1).gather(1, ids[0, 1:, None])[:, 0].cpu().numpy().reshape(-1, 3)
        keep_from = covered - start_ev
        all_lp[covered: end_ev] = lp[keep_from:]
        covered = end_ev
    x = all_lp[first:].mean(0); return dict(ll=float(x.sum()), ll_time=float(x[0]), ll_dur=float(x[1]), ll_note=float(x[2]), cut=full > 1023)


def score():
    import torch, pickle
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM
    pairs = json.loads((OUT / "pairs.json").read_text()); ref = pickle.load(open(OUT / "reference.pkl", "rb")); cut = json.loads((OUT / "cutoff.json").read_text())["cutoff"]; rows = []
    for name, repo in (("self", "small"), ("other", "medium")):
        m = AutoModelForCausalLM.from_pretrained(f"stanford-crfm/music-{repo}-800k").to("mps").eval()
        for k, p in enumerate(pairs):
            q = [x[2] for x in p["human"]]; random.Random(k).shuffle(q); shuffled = [[x[0], x[1], y] for x, y in zip(p["human"], q)]
            for who, cont in (("human", p["human"]), ("ai", p["ai"]), ("shuffled", shuffled)):
                rows.append(dict(pair=k, who=who, model=name, notes=len(cont), commonness=commonness([tuple(x) for x in cont], ref), **ll(m, p["prompt"], cont, p["program"])))
        del m
    d = pd.DataFrame(rows); d.to_csv(ROOT / "results" / "composition_scores.csv", index=False); rng = np.random.default_rng(SEED); out = []
    for name in ("self", "other"):
        for subset in ("all", "distinctive", "common"):
            q = d[(d.model == name) & (d.who != "shuffled")].dropna(subset=["commonness"]); q = q if subset == "all" else q[(q.commonness < cut) == (subset == "distinctive")]
            y, s = (q.who == "ai").values, q.ll.values; auc = roc_auc_score(y, s) if len(set(y)) == 2 else np.nan; b = []
            for _ in range(2000):
                i = rng.integers(0, len(y), len(y))
                if len(set(y[i])) == 2: b.append(roc_auc_score(y[i], s[i]))
            t = np.quantile(s[y], .2); h = q[q.who == "human"]; rho = stats.spearmanr(h.commonness, h.ll)
            out.append(dict(detector=name, subset=subset, n_human=int((~y).sum()), n_ai=int(y.sum()), auc=auc, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), human_flagged_at_80=float((s[~y] >= t).mean()), rho_common_ll=rho[0], p_rho=rho[1]))
    o = pd.DataFrame(out); o.to_csv(ROOT / "results" / "composition_summary.csv", index=False); print("cutoff", cut); print(o.to_string(index=False, float_format="%.3f")); print("composition DONE", flush=True)


if __name__ == "__main__":
    {"corpus": corpus, "generate": generate, "score": score}[sys.argv[1]]()
