"""Stage B tables, as fixed in STAGE_B_PROTOCOL.md. Reads results/stage_b/*.csv and data/fp/stage_b_*.npz; sets that are not scored yet are skipped.

Writes results/stage_b_gate.csv, stage_b_rates.csv, stage_b_tests.csv, stage_b_attribution.csv, stage_b_purpose_built.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests
import material as M, detectors as D, cepstral as C, analyse as A

R = M.ROOT / "results"; S = R / "stage_b"
DET = {"spec_a120": "SpecTTTra alpha 120 s", "spec_g120": "SpecTTTra gamma 120 s", "spec_a5_mean": "SpecTTTra alpha 5 s", "spec_g5_mean": "SpecTTTra gamma 5 s", "fourier_codec": "Fourier, fitted on a codec", "fourier_sonics": "Fourier, fitted on Suno/Udio",
       "cepstral_codec": "Shift-invariant, fitted on a codec", "lofcz": "lofcz (published)", "ast60": "AST 60 s (published)"}
PAIRS = {"lstm": [(f"lstm_{t}", f"conv_{t}") for t in M.TONES], "lstm_mix": [("lstm_crunch", "conv_crunch")], "gset": [("nam", "conv"), ("lstm", "conv")], "dsp": [(c, "untouched") for c in ("sampler_12bit", "channel_vocoder", "hard_clip", "held_chord")],
         "sep": [(f"{m}_{p}", f"true_{p}") for p in ("vocals", "novocals") for m in ("htdemucs", "roformer")], "voice": [(f"{v}_{p}", f"true_{p}") for p in ("vocal", "mix") for v in ("bigvgan", "seedvc")]}
LONG = ("lstm_mix", "dsp")                                                             # 120 s of audio; everything else is held to the 30 s gate


def load(w):
    if not (S / f"{w}_cpu.csv").exists(): return None
    d = pd.read_csv(S / f"{w}_cpu.csv"); d["row"] = np.arange(len(d)); d["item"] = d["item"].astype(str)
    for part in ("spec", "ast"):
        if (S / f"{w}_{part}.csv").exists(): q = pd.read_csv(S / f"{w}_{part}.csv"); q["item"] = q["item"].astype(str); d = d.merge(q.drop(columns=[c for c in ("medley",) if c in q]), on=["cond", "item"], how="left")
    return d


def gate():
    m = np.load(M.DATA / "fp/codec_songs.npz"); X, meta = m["X"], m["meta"]; te = meta[:, 0] == "test"; rows = []
    for level, w in (("120 s", "controls120"), ("30 s", "controls30")):
        d = load(w); ai = d.cond == "ai_sonics"
        for k in DET:
            if k in ("fourier_codec", "cepstral_codec"):                                 # these know EnCodec, not Suno: their positives are coded songs, as in the main study
                f = (lambda x: D.fourier_score("fourier_codec", x)) if k == "fourier_codec" else (lambda x: C.cepstral_score_fp("cepstral_codec", x)[0]); a, h = (np.array([f(x) for x in X[te & (meta[:, 2] == t)]]) for t in ("encodec", "real"))
            elif k in d and d[k].notna().any(): a, h = d.loc[ai, k].dropna().values, d.loc[~ai, k].dropna().values
            else: continue
            rows.append(dict(level=level, detector=k, n_ai=len(a), n_human=len(h), ai_flagged=(a > .5).mean(), human_flagged=(h > .5).mean(), passed=bool((a > .5).mean() >= .8 and (h > .5).mean() <= .1)))
    return pd.DataFrame(rows)


def tests(G):
    ok = {(g.level, g.detector): g.passed for g in G.itertuples()}; rng = np.random.default_rng(M.SEED); T, Q = [], []
    for w, pairs in PAIRS.items():
        d = load(w)
        if d is None: continue
        for k in DET:
            if k not in d or d[k].isna().all(): continue
            p = d.pivot_table(index="item", columns="cond", values=k, sort=False); Q += [dict(set=w, cond=c, detector=k, n=int(p[c].notna().sum()), flagged=(p[c].dropna() > .5).mean(), median=p[c].median()) for c in p]; fam = []
            for t, c in pairs:
                if t in p and c in p: q = p[[t, c]].dropna(); fam.append(dict(set=w, test=t, control=c, detector=k, gate=ok.get(("120 s" if w in LONG else "30 s", k), False), **A.compare(q[t].values, q[c].values, .5, rng, len(pairs))))
            if fam:
                for f, h, h2 in zip(fam, multipletests([f["p_mcnemar"] for f in fam], method="holm")[1], multipletests([f["p_wilcoxon"] for f in fam], method="holm")[1]): f.update(p_holm=h, p_shift_holm=h2)
            T += fam
    return pd.DataFrame(T), pd.DataFrame(Q)


def attribution():
    rows = []
    for w in PAIRS:
        d = load(w)
        if d is None: continue
        for c, g in d.groupby("cond", sort=False): rows.append(dict(set=w, cond=c, n=len(g), **{l: (g.comb == l).mean() for l in ("none", "hardware", "unidentified", "upsampler_44k1", "encodec_family")}, median_z_decoder=g.z_decoder.median(), median_z_other=g.z_other.median()))
    return pd.DataFrame(rows)


def fitted(xa, xb, ya=None, yb=None, seed=0):
    """5-fold, both versions of an item in one fold. ya, yb: score another pair of conditions with the same folds. -> scores of the changed and the plain version"""
    n = len(xa); fold = np.random.default_rng(seed).permutation(n) % 5; sa, sb = np.zeros(n), np.zeros(n); ya, yb = (xa, xb) if ya is None else (ya, yb)
    for k in range(5): m = LogisticRegression(C=1.0, max_iter=300).fit(np.r_[xa[fold != k], xb[fold != k]], np.r_[np.ones((fold != k).sum()), np.zeros((fold != k).sum())]); sa[fold == k], sb[fold == k] = m.decision_function(ya[fold == k]), m.decision_function(yb[fold == k])
    return sa, sb


def purpose_built():
    rows = []
    def add(name, seen, s): a, b = s; w = np.where(a > b, 1.0, np.where(a == b, .5, 0)); bs = np.random.default_rng(1).choice(w, (4000, len(w))).mean(1); rows.append(dict(tested_on=name, fitted_on=seen, n=len(w), pairs_right=w.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    for w, plain, change in (("sep", "true", ("htdemucs", "roformer")), ("voice", "true", ("bigvgan", "seedvc")), ("lstm", "conv", ("lstm",))):
        d = load(w)
        if d is None: continue
        X = np.load(M.DATA / "fp" / f"stage_b_{w}.npz")["X"]; at = lambda c: X[d[d.cond == c].sort_values("item").row.values]
        for part in {"sep": ("vocals", "novocals"), "voice": ("vocal", "mix"), "lstm": M.TONES}[w]:
            b = at(f"{plain}_{part}"); q = {c: at(f"{c}_{part}") for c in change if f"{c}_{part}" in set(d.cond)}
            for c, a in q.items():
                add(f"{c}_{part}", "same process", fitted(a, b))
                for o in q:
                    if o != c: add(f"{c}_{part}", f"{o}_{part}", fitted(q[o], b, a, b))
        if w == "lstm":
            for t in M.TONES:
                for o in M.TONES:
                    if o != t: add(f"lstm_{t}", f"lstm_{o}", fitted(at(f"lstm_{o}"), at(f"conv_{o}"), at(f"lstm_{t}"), at(f"conv_{t}")))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 300); f = dict(index=False, float_format="%.3f")
    G = gate(); G.to_csv(R / "stage_b_gate.csv", index=False); print(G.to_string(**f)); T, Q = tests(G); T.to_csv(R / "stage_b_tests.csv", index=False); Q.to_csv(R / "stage_b_rates.csv", index=False)
    print(T[["set", "test", "detector", "gate", "n", "ctrl_rate", "test_rate", "diff", "lo", "hi", "p_holm", "logit_shift", "p_shift_holm"]].to_string(**f)); a = attribution(); a.to_csv(R / "stage_b_attribution.csv", index=False); print(a.to_string(**f)); p = purpose_built(); p.to_csv(R / "stage_b_purpose_built.csv", index=False); print(p.to_string(**f))
