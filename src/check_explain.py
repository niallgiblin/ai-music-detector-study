"""Stage E (STAGE_E_PROTOCOL.md): is the explanation right, and what does it say about the 28 false flags?

    python src/check_explain.py audio              full-precision 16 kHz copies in data/stage_e (once)
    python src/check_explain.py run <detector>... [time] [bands]   effects, known-answer hybrids and the swap test; results/stage_e/<detector>_<axis>_{effects,hybrids,swaps}.csv
    python src/check_explain.py stems [detector]   the same for drums, bass and vocals of the MUSDB songs
    python src/check_explain.py summary | habit | coverage
    python src/check_explain.py tool spec | ast | summary      the `whyflagged explain` command on the same flags, with the music it ships
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import sys, time, zlib, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soxr
import material as M, detectors as D, explain as E

OUT = M.ROOT / "results/stage_e"; AUD = M.DATA / "stage_e"; DET = ["spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics", "cepstral_codec", "lofcz", "ast60"]
RUN = ["spec_a120", "spec_g120", "spec_a5_mean", "fourier_sonics", "ast60"]; TOP = dict(time=3, bands=2); KIND = dict(time=E.Time, bands=E.Bands); STEMS = ("drums", "bass", "vocals"); WORKERS = int(os.environ.get("WORKERS", 4))
seed = lambda *a: np.random.default_rng(zlib.crc32("|".join(map(str, a)).encode()))


def table():
    def join(d, w):
        t = None
        for k in ("cpu", "spec", "ast"):
            q = pd.read_csv(M.ROOT / "results" / d / f"{w}_{k}.csv", dtype={"item": str}); q = q[["cond", "item"] + [c for c in DET if c in q]]; t = q if t is None else t.merge(q, on=["cond", "item"])
        return t
    a, b = join("stage_b", "controls120"), join("stage_d", "master"); return pd.concat([a[a.cond != "human_musdb"], b[b.cond == "untouched"].assign(cond="musdb")], ignore_index=True)


def cast():
    """Who plays which part: flagged songs, donors A and B (half FMA, half MUSDB), and the human and AI halves of the hybrids."""
    t = table(); h = t[t.cond != "ai_sonics"]; ai = t[(t.cond == "ai_sonics") & (t[RUN] > .9).all(axis=1)]; calm = h[(h[DET] <= .5).all(axis=1) & (h[RUN] < .2).all(axis=1)]; g = seed("cast")
    f, m = (calm[calm.cond == c].sample(frac=1, random_state=g.integers(1 << 31)) for c in ("human_fma", "musdb")); ids = lambda q: list(zip(q.cond, q["item"]))
    return dict(flagged=h[(h[DET] > .5).any(axis=1)], A=ids(f[:4]) + ids(m[:4]), B=ids(f[4:8]) + ids(m[4:8]), base=ids(f[8:14]) + ids(m[8:14]), ai=ids(ai.sample(12, random_state=g.integers(1 << 31))))


def copies(x):
    """What the detectors hear: 16 kHz after the SONICS MP3 step, and for ast60 the middle 60 s without it."""
    x16 = soxr.resample(x, M.SR, 16000, quality="VHQ"); n = 960000; y = E.fit(x16, max(n, len(x16))); i = max(0, (len(x16) - n) // 2); return dict(m16=D.to_sonics_format(x)[0].astype(np.float32), x60=y[i: i + n].astype(np.float32))


path = lambda a: AUD / f"{a[0]}_{zlib.crc32(a[1].encode()):08x}.npz"
def audio(a):
    import score as S
    if not path(a).exists(): np.savez(path(a), **copies(M.backing(a[1]) if a[0] == "musdb" else S.load_song(M.DATA / ("fma/test" if a[0] == "human_fma" else "sonics/test") / f"{a[1]}.mp3")[0]))
heard = lambda det, a: np.load(path(a))["x60" if det == "ast60" else "m16"]


def scorer(det):
    if det == "ast60": import stage_b_score as B; return lambda y: B.ast60((np.clip(np.round(y * 16384), -32768, 32767) / 16384).astype(np.float32))      # 15-bit steps, like the copies behind the stored scores: full precision undoes one flag
    if det == "fourier_sonics": return lambda y: D.fourier_score(det, D.fingerprint(y, *D.BANDS[det])[0])
    return lambda y: float(D.spec_scores(det.removesuffix("_mean"), E.fit(y, max(len(y), 1920000)), "mps").mean())


def auc(e, on): return float(np.mean([(a > b) + .5 * (a == b) for a in e[on] for b in e[~on]]))


def measure(det, ax, f, parts, A, g, quick=False):
    """Time: Hadamard design. Bands: Shapley values (see Changes in the protocol). `quick` for hybrids and ast60."""
    return E.effects(f, parts, A, 1 if quick else 4, g) if ax == "time" else E.shapley(f, parts, A, 3 if quick else 10, g)


def run(det, axes=("time", "bands")):
    t0 = time.time(); c = cast(); f = scorer(det); A, B = ([heard(det, a) for a in c[k]] for k in "AB"); R, H, W = [], [], []; fl = c["flagged"]; fl = fl[fl[det] > .5]
    for _, r in fl.iterrows():
        x = heard(det, (r.cond, r["item"])); p = f(x)
        for ax, parts in ((a, KIND[a](x)) for a in axes):
            g = seed(det, r["item"], ax); e = measure(det, ax, f, parts, A, g, det == "ast60"); R += [dict(detector=det, cond=r.cond, item=r["item"], stored=r[det], p=p, axis=ax, part=n, k=i, effect=v) for i, (n, v) in enumerate(zip(parts.names, e))]; k = TOP[ax]; o = np.argsort(-e)
            bs = B if det != "ast60" else B[::2]; sets = [("top", o[:k])] + [("random", g.choice(parts.n, k, replace=False)) for _ in range(4 if det == "ast60" else 10)]
            for name, s in sets: W += [dict(detector=det, item=r["item"], axis=ax, swap=name, parts=" ".join(map(str, s)), donor=j, before=E.logit(p), after=v) for j, v in enumerate(E.without(f, parts, s, bs))]
    print(det, "flags done", f"{time.time() - t0:.0f}s", flush=True)
    for j, (h, a) in enumerate(list(zip(c["base"], c["ai"]))[: 6 if det == "ast60" else 12]):
        x, y = heard(det, h), heard(det, a); y = E.fit(y, len(x))
        for ax, parts, k in ((a, KIND[a](x), dict(time=4, bands=3)[a]) for a in axes):
            g = seed(det, "hybrid", j, ax); i = int(g.integers(parts.n - k + 1)); on = np.zeros(parts.n, bool); on[i: i + k] = True; z = parts.swap(~on, y); e = measure(det, ax, f, KIND[ax](z), A, g, True)
            H.append(dict(detector=det, axis=ax, human=h[1], ai=a[1], ai_parts=" ".join(map(str, np.flatnonzero(on))), p_human=f(x), p_ai=f(y), p_hybrid=f(z), auc=auc(e, on), top_is_ai=bool(on[e.argmax()])))
    OUT.mkdir(parents=True, exist_ok=True)
    for ax in axes:
        for n, q in (("effects", R), ("swaps", W), ("hybrids", H)): q = pd.DataFrame(q); q[q.axis == ax].to_csv(OUT / f"{det}_{ax}_{n}.csv", index=False)
    print(det, "DONE", f"{time.time() - t0:.0f}s", flush=True)


def stem(song, s):
    home = next(d for d in ("musdb", "musdb_train") if (M.DATA / d / song).exists()); raw = (M.DATA / home / song / f"{s}.wav").read_bytes(); at = raw.index(b"data") + 8
    x = np.frombuffer(raw[at: at + (len(raw) - at) // 4 * 4], "<i2").reshape(-1, 2)[20 * M.SR: 140 * M.SR].mean(1) / 32768; return np.pad(x, (0, 120 * M.SR - len(x)))


def stem_audio(a):
    """Every remix of one song: all 8 combinations with 3 donors from A, single swaps with 3 donors from B."""
    song, dA, dB, need = a; own = {s: stem(song, s) for s in STEMS}; rms = lambda x: np.sqrt((x ** 2).mean()); out = []; seen = False
    for pool, donors in (("A", dA), ("B", dB)):
        for d in donors:
            alt = {s: (lambda y: y * rms(own[s]) / max(rms(y), 1e-9))(stem(d, s)) for s in STEMS}
            for keep in itertools.product((1, 0), repeat=3):
                if (pool == "B" and sum(keep) != 2) or (sum(keep) == 3 and seen): continue
                seen |= sum(keep) == 3; z = copies(M.normalise(sum(own[s] if k else alt[s] for s, k in zip(STEMS, keep)))); out.append((pool, d if sum(keep) < 3 else "", keep, {k: z[k] for k in need}))
    return song, out


def stems(only=RUN):
    """`only` redoes some detectors and keeps the other rows."""
    t0 = time.time(); c = cast(); fl = c["flagged"]; fl = fl[(fl.cond == "musdb") & (fl[list(only)] > .5).any(axis=1)]; dA, dB = ([i for k, i in c[p] if k == "musdb"][:3] for p in "AB"); dets = {r["item"]: [d for d in only if r[d] > .5] for _, r in fl.iterrows()}; rows = []
    J = [(s, dA, dB, sorted({"x60" if d == "ast60" else "m16" for d in ds})) for s, ds in dets.items()]
    with ProcessPoolExecutor(WORKERS) as ex:
        for song, out in ex.map(stem_audio, J):
            for det in dets[song]: f = scorer(det); rows += [dict(detector=det, item=song, pool=p, donor=d, **dict(zip(STEMS, k)), logit=E.logit(f(z["x60" if det == "ast60" else "m16"]))) for p, d, k, z in out]
    OUT.mkdir(parents=True, exist_ok=True); new = pd.DataFrame(rows); f = OUT / "stems.csv"
    if f.exists(): old = pd.read_csv(f, keep_default_na=False); new = pd.concat([old[~old.detector.isin(only)], new])
    new.to_csv(f, index=False); print("stems DONE", len(rows), f"{time.time() - t0:.0f}s", flush=True)


def stem_effects():
    """Main effect of each stem from donors A, and what swapping it for a stem of donors B does."""
    d = pd.read_csv(OUT / "stems.csv", keep_default_na=False); rows = []
    for (det, item), g in d.groupby(["detector", "item"], sort=False):
        full = g[g.donor == ""].iloc[0]; a = pd.concat([pd.concat([q, full.to_frame().T]) for _, q in g[(g.pool == "A") & (g.donor != "")].groupby("donor")]); a[[*STEMS, "logit"]] = a[[*STEMS, "logit"]].astype(float); b = g[g.pool == "B"]
        rows += [dict(detector=det, item=item, axis="stem", part=s, effect=a[a[s] == 1].logit.mean() - a[a[s] == 0].logit.mean(), before=full.logit, after=b[b[s] == 0].logit.mean(), cleared=(b[b[s] == 0].logit < 0).mean()) for s in STEMS]
    return pd.DataFrame(rows)


def summary():
    from scipy.stats import wilcoxon
    from statsmodels.stats.multitest import multipletests
    read = lambda n: pd.concat([pd.read_csv(p, dtype={"item": str}) for d in RUN for a in KIND if (p := OUT / f"{d}_{a}_{n}.csv").exists()], ignore_index=True)
    R, W, H = read("effects"), read("swaps"), read("hybrids"); u = R.drop_duplicates(["detector", "item"]); print(f"1. Reproduction: {len(u)} flags, largest difference {(u.p - u.stored).abs().max():.4f}, still flagged {(u.p > .5).sum()}")
    print("\n2. Known answer"); h = H.groupby(["axis", "detector"]).agg(n=("auc", "size"), auc=("auc", "mean"), worst=("auc", "min"), top_is_ai=("top_is_ai", "mean")); print(h.round(2).to_string()); h.reset_index().to_csv(M.ROOT / "results/stage_e_hybrids.csv", index=False)
    W["drop"] = W.before - W.after; W["cleared"] = W.after < 0; w = W.groupby(["axis", "detector", "item", "swap"])[["drop", "cleared"]].mean().unstack(); w.columns = [f"{a}_{b}" for a, b in w.columns]; w = w.reset_index(); S = None
    if (OUT / "stems.csv").exists():
        S = stem_effects(); S["drop"] = S.before - S.after; r = []
        for (d, i), g in S.groupby(["detector", "item"], sort=False): t = g.effect.idxmax(); o = g.drop(index=t); r.append(dict(axis="stem", detector=d, item=i, drop_top=g.loc[t, "drop"], drop_random=o["drop"].mean(), cleared_top=g.loc[t, "cleared"], cleared_random=o.cleared.mean()))
        w = pd.concat([w, pd.DataFrame(r)], ignore_index=True); S.to_csv(M.ROOT / "results/stage_e_stems.csv", index=False)
    w.to_csv(M.ROOT / "results/stage_e_swaps.csv", index=False); T = []
    for a, g in w.groupby("axis", sort=False): T.append(dict(axis=a, flags=len(g), drop_top=g.drop_top.mean(), drop_random=g.drop_random.mean(), top_better=(g.drop_top > g.drop_random).sum(), cleared_top=g.cleared_top.mean(), cleared_random=g.cleared_random.mean(), p=wilcoxon(g.drop_top, g.drop_random, alternative="greater").pvalue))
    T = pd.DataFrame(T); T["p_holm"] = multipletests(T.p, method="holm")[1]; T["passed"] = T.p_holm < .05; T.to_csv(M.ROOT / "results/stage_e_tests.csv", index=False)
    print("\n3. Real flags: top parts against random parts, donors B"); print(T.round(4).to_string(index=False)); print(w.groupby(["axis", "detector"])[["drop_top", "drop_random", "cleared_top", "cleared_random"]].mean().round(2).to_string())
    t = w[w.axis == "time"]; loc = t[(t.cleared_top >= .5) & (t.cleared_random < .5)]; print(f"\nLocal flags: {len(loc)} of {len(t)}; cleared by random windows as well: {(t.cleared_random >= .5).sum()}"); print(loc.round(2).to_string(index=False))
    q = R.sort_values("effect", ascending=False).groupby(["detector", "item", "axis"], sort=False).agg(p=("p", "first"), top=("part", lambda v: ", ".join(v[:2])), top_effect=("effect", "first"), total=("effect", "sum")).reset_index(); q.to_csv(M.ROOT / "results/stage_e_flags.csv", index=False)
    print("\nBands, mean effect"); print(R[R.axis == "bands"].pivot_table(index="detector", columns="k", values="effect").set_axis([p for p in R[R.axis == "bands"].drop_duplicates("k").sort_values("k").part], axis=1).round(2).to_string())
    if S is not None: print("\nStems, mean effect"); print(S.pivot_table(index="detector", columns="part", values="effect").round(2).to_string()); print("largest:", S.loc[S.groupby(["detector", "item"]).effect.idxmax()].part.value_counts().to_dict())


def habit():
    """Added after the results: are the top bands a fact about the song or a habit of the detector? Swaps the two bands with the largest mean effect in the detector's OTHER flags, donors B."""
    c = cast(); rows = []
    for det in RUN:
        e = pd.read_csv(OUT / f"{det}_bands_effects.csv", dtype={"item": str}); m = e.pivot_table(index="item", columns="k", values="effect"); f = scorer(det); B = [heard(det, a) for a in c["B"]][:: 2 if det == "ast60" else 1]
        if len(m) < 2: continue
        for item, own in m.iterrows():
            top = set(np.argsort(-own.values)[:2]); usual = set(np.argsort(-m.drop(item).mean().values)[:2]); x = heard(det, (e[e.item == item].cond.iloc[0], item)); P = E.Bands(x); full = E.logit(f(x)); a = E.without(f, P, sorted(top), B); b = a if usual == top else E.without(f, P, sorted(usual), B)
            rows.append(dict(detector=det, item=item, own=" ".join(map(str, sorted(top))), usual=" ".join(map(str, sorted(usual))), same=usual == top, drop_own=full - a.mean(), drop_usual=full - b.mean(), cleared_own=(a < 0).mean(), cleared_usual=(b < 0).mean()))
    pd.DataFrame(rows).to_csv(M.ROOT / "results/stage_e_habit.csv", index=False)


def advice(a):
    """What WhyFlagged says about the same 120 s (for FMA the whole file)."""
    sys.path.insert(0, str(M.ROOT)); from whyflagged import diagnostics as W, findings as F, cli; cond, item = a
    if cond == "human_fma": f = cli.scan(M.DATA / "fma/test" / f"{item}.mp3")["findings"]
    else: x = M.backing(item); f = F.findings(W.summarise(W.measure(x[:, None], M.SR)), dict(seconds=len(x) / M.SR, sample_rate=M.SR))
    return dict(cond=cond, item=item, **{l: ";".join(q["id"] for q in f if q["level"] == l) for l in ("caution", "info")})


def coverage():
    """Does WhyFlagged warn about the human songs that detectors flag?"""
    h = table(); h = h[h.cond != "ai_sonics"]
    with ProcessPoolExecutor(WORKERS) as ex: t = h.merge(pd.DataFrame(ex.map(advice, list(zip(h.cond, h["item"])), chunksize=4)), on=["cond", "item"])
    t["n_flags"] = (t[DET] > .5).sum(axis=1); t.to_csv(M.ROOT / "results/stage_e_coverage.csv", index=False)
    for n, g in (("flagged", t[t.n_flags > 0]), ("not flagged", t[t.n_flags == 0])): print(f"{n}: {len(g)} human songs, a warning for {(g.caution != '').sum()}, nothing at all for {((g.caution == '') & (g['info'] == '')).sum()}")


TOOL = {"spec_g120": "spec_g120", "spec_a120": "spec_a120", "spec_a5_mean": "spec_a5", "ast60": "ast60"}
def tool(part):
    """`whyflagged explain` itself, from files on disk, on the flags of SpecTTTra (part "spec") or ast60 (part "ast"), with the music it ships."""
    import json, soundfile as sf; from whyflagged import explain as X; t0 = time.time(); fl = cast()["flagged"]; dets = ["ast60"] if part == "ast" else [d for d in TOOL if d != "ast60"]; out = []
    for _, r in fl[(fl[dets] > .5).any(axis=1)].iterrows():
        song, stems = M.DATA / "fma/test" / f"{r['item']}.mp3", None
        if r.cond == "musdb":
            h = AUD / "tool" / f"{zlib.crc32(r['item'].encode()):08x}"; stems = h / "stems"; song = h / "mix.flac"
            if not song.exists(): stems.mkdir(parents=True, exist_ok=True); q = {s: stem(r["item"], s) / 4 for s in STEMS}; [sf.write(stems / f"{s}.flac", y, M.SR, subtype="PCM_24") for s, y in q.items()]; sf.write(song, sum(q.values()), M.SR, subtype="PCM_24")
        q = X.explain(song, stems, ast=part == "ast"); q["item"] = r["item"]; out.append(q); print(r["item"], [(d["id"], round(d["score"], 3)) for d in q["detectors"] if d["flagged"]], f"{time.time() - t0:.0f}s", flush=True)
        (OUT / f"tool_{part}.json").write_text(json.dumps(out, indent=1))
    print("tool", part, "DONE", f"{time.time() - t0:.0f}s")


def tool_summary():
    import json; from scipy.stats import wilcoxon; from statsmodels.stats.multitest import multipletests
    fl = cast()["flagged"].set_index("item"); old = pd.read_csv(M.ROOT / "results/stage_e_flags.csv"); S = pd.read_csv(M.ROOT / "results/stage_e_stems.csv"); rows = []
    for part in ("spec", "ast"):
        for q in json.loads((OUT / f"tool_{part}.json").read_text()):
            for det, id in TOOL.items():
                if fl.loc[q["item"], det] <= .5 or (det == "ast60") != (part == "ast"): continue
                d = next(v for v in q["detectors"] if v["id"] == id); r = dict(detector=det, item=q["item"], stored=fl.loc[q["item"], det], score=d["score"], stems_score=d.get("stems_score"))
                for k in ("bands", "stems"):
                    if k in d: c = d[k]["check"]; r |= {f"{k}_top": " + ".join(d[k]["top"]), f"{k}_first": max(d[k]["parts"], key=lambda p: p["effect"])["name"], f"{k}_drop": c["drop"], f"{k}_others": c["others_drop"], f"{k}_cleared": c["cleared"] / c["tries"], f"{k}_others_cleared": c["others_cleared"] / c["others_tries"], f"{k}_clear": d[k]["clear"]}
                o = old[(old.detector == det) & (old["item"] == q["item"]) & (old.axis == "bands")]; r["bands_before"] = o.top.iloc[0].split(", ")[0]; s = S[(S.detector == det) & (S["item"] == q["item"])]; r["stems_before"] = s.loc[s.effect.idxmax(), "part"] if len(s) else None; rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(M.ROOT / "results/stage_e_tool.csv", index=False); print(t.drop(columns=["bands_before", "stems_before"]).round(2).to_string()); g = (t.score - t.stored).abs(); print(f"\n1. {len(t)} flags, largest difference {g.max():.3f}, over 0.05: {(g > .05).sum()}, lost: {(t.score <= .5).sum()}"); P = []
    for k in ("bands", "stems"): q = t[t[f"{k}_drop"].notna()]; P.append(wilcoxon(q[f"{k}_drop"], q[f"{k}_others"], alternative="greater").pvalue); print(f"{k}: {len(q)} flags, drop {q[k + '_drop'].mean():.2f} against {q[k + '_others'].mean():.2f}, better in {(q[k + '_drop'] > q[k + '_others']).sum()}, cleared {q[k + '_cleared'].mean():.0%} against {q[k + '_others_cleared'].mean():.0%}, says clear {q[k + '_clear'].astype(bool).sum()}, same first part as before {(q[k + '_first'].str.replace(' Hz', '') == q[k + '_before'].str.replace(' Hz', '')).sum()}")
    print("Holm p:", dict(zip(("bands", "stems"), multipletests(P, method="holm")[1])))


if __name__ == "__main__":
    do = sys.argv[1]
    if do == "tool": tool_summary() if sys.argv[2] == "summary" else tool(sys.argv[2])
    if do == "coverage": coverage()
    if do == "habit": habit()
    if do == "summary": summary()
    if do == "audio":
        AUD.mkdir(parents=True, exist_ok=True); t = time.time(); c = cast(); J = list(zip(c["flagged"].cond, c["flagged"]["item"])) + c["A"] + c["B"] + c["base"] + c["ai"]
        with ProcessPoolExecutor(WORKERS) as ex: list(ex.map(audio, J))
        print("audio DONE", len(J), "songs", f"{time.time() - t:.0f}s"); print({k: [i for _, i in c[k]] for k in ("A", "B")})
    if do == "run": ax = tuple(a for a in sys.argv[2:] if a in KIND) or tuple(KIND); [run(d, ax) for d in sys.argv[2:] if d not in KIND]
    if do == "stems": stems(sys.argv[2:] or RUN)
