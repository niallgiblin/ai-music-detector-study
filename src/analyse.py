"""Flag rates, paired tests and score shifts, as fixed in PROTOCOL.md. Writes results/summary_*.csv."""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
import material as M, detectors as D

R = M.ROOT / "results"
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))


def load(which):
    """Scores plus Fourier probabilities, one row per item."""
    s, f = pd.read_csv(R / f"scores_{which}.csv"), np.load(M.DATA / "fp" / f"{which}.npz")
    for n in ("fourier_codec", "fourier_sonics"):
        s[n] = [D.fourier_score(n, x) for x in f[n]]
    s["fourier_sonics_nomp3"] = [D.fourier_score("fourier_sonics_nomp3", x) for x in f["fourier_sonics_nomp3"]]
    return s


def wilson(k, n, alpha=0.05):
    return proportion_confint(k, n, alpha=alpha, method="wilson")


def newcombe_paired(b, c, both, neither, alpha=0.05):
    """(1-alpha) interval for a paired difference in rates (Newcombe 1998, method 10). b: only test flagged; c: only control."""
    n = b + c + both + neither; p1, p2 = (both + b) / n, (both + c) / n
    l1, u1 = wilson(both + b, n, alpha=alpha); l2, u2 = wilson(both + c, n, alpha=alpha)
    A = (both + b) * (c + neither) * (both + c) * (b + neither)
    num = both * neither - b * c
    num = max(num - n / 2, 0) if num > 0 else num               # Newcombe's continuity correction
    phi = 0.0 if A == 0 else num / np.sqrt(A)
    d = p1 - p2
    return d, d - np.sqrt(max(0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)), d + np.sqrt(max(0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))


def compare(test, ctrl, thr, rng, n_family=3):
    t, c = test > thr, ctrl > thr
    b, cc, both, nei = int((t & ~c).sum()), int((~t & c).sum()), int((t & c).sum()), int((~t & ~c).sum())
    d, lo, hi = newcombe_paired(b, cc, both, nei, alpha=0.05)
    _, lo_adj, hi_adj = newcombe_paired(b, cc, both, nei, alpha=0.05 / max(1, n_family))
    _, _, hi_ni95 = newcombe_paired(b, cc, both, nei, alpha=0.10)   # one-sided 95% non-inferiority upper bound
    diff = logit(test) - logit(ctrl); boot = np.median(rng.choice(diff, (4000, len(diff))), axis=1)
    return dict(n=len(t), test_rate=t.mean(), ctrl_rate=c.mean(), only_test=b, only_ctrl=cc,
                diff=d, lo=lo, hi=hi, lo_adj=lo_adj, hi_adj=hi_adj, hi_ni95=hi_ni95,
                ni_pass_5pct=bool(hi < 0.05), ni_pass_5pct_adj=bool(hi_adj < 0.05),
                p_mcnemar=stats.binomtest(b, b + cc, 0.5).pvalue if b + cc else 1.0,
                logit_shift=np.median(diff), shift_lo=np.percentile(boot, 2.5), shift_hi=np.percentile(boot, 97.5),
                p_wilcoxon=stats.wilcoxon(diff).pvalue if np.any(diff) else 1.0)


def main():
    rng = np.random.default_rng(M.SEED)
    ctl, c30 = load("controls"), load("controls30")
    held = np.load(M.DATA / "fp" / "codec_songs.npz"); m = held["meta"]
    codec_ai = np.array([D.fourier_score("fourier_codec", x) for x in held["X"][(m[:, 0] == "test") & (m[:, 2] != "real")]])
    codec_hu = np.array([D.fourier_score("fourier_codec", x) for x in held["X"][(m[:, 0] == "test") & (m[:, 2] == "real")]])

    def controls(col, short):
        if col == "fourier_codec": return codec_ai, codec_hu
        d = c30 if short else ctl
        return d.loc[d.set == "ai_sonics", col].values, d.loc[d.set != "ai_sonics", col].values

    cols = {"clips": ["spec_a5_mean", "spec_a5_max", "spec_g5_mean", "spec_g5_max", "fourier_codec", "fourier_sonics"],
            "medleys": ["spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics"],
            "mixes": ["spec_a120", "spec_g120", "spec_a5_mean", "spec_g5_mean", "fourier_codec", "fourier_sonics"]}
    gate, rates, tests = [], [], []
    for which, cs in cols.items():
        if not (R / f"scores_{which}.csv").exists(): print("not scored yet:", which); continue
        short = which == "clips"; thr = {}
        for col in cs:
            ai, hu = controls(col, short); thr[col] = {"0.5": 0.5, "95% recall": float(np.quantile(ai, 0.05))}
            gate.append(dict(level=which, detector=col, n_ai=len(ai), n_human=len(hu), ai_flagged=(ai > .5).mean(), human_flagged=(hu > .5).mean(), t95=thr[col]["95% recall"],
                             human_flagged_t95=(hu > thr[col]["95% recall"]).mean(), passed=bool((ai > .5).mean() >= .8 and (hu > .5).mean() <= .1)))
        df = load(which); df["lv"] = df.level if "level" in df else 0
        for lv, g in df.groupby("lv"):
            W = {col: g.pivot(index="item", columns="cond", values=col).dropna() for col in cs}
            for col, w in W.items():
                for tname, t in thr[col].items():
                    for c in w.columns:
                        k = int((w[c] > t).sum()); lo, hi = wilson(k, len(w))
                        rates.append(dict(level=which, gain=lv, detector=col, threshold=tname, cond=c, n=len(w), flagged=k, rate=k / len(w), lo=lo, hi=hi, median_score=w[c].median()))
                    pairs = [("primary", f"nam_{x}", f"conv_{x}") for x in M.TONES] + [("secondary", f"rig_{x}", f"conv_{x}") for x in M.TONES] + [("sensitivity", c, "conv_crunch") for c in ("codec_encodec",)]
                    for fam, a, b in pairs:
                        nfam = 3 if fam in ("primary", "secondary") else 1
                        if a in w and b in w: tests.append(dict(level=which, gain=lv, detector=col, threshold=tname, family=fam, test=a, control=b, **compare(w[a].values, w[b].values, t, rng, n_family=nfam)))
    T = pd.DataFrame(tests)
    for c in ("p_mcnemar", "p_wilcoxon"):
        T[c + "_holm"] = T.groupby(["level", "gain", "detector", "threshold", "family"])[c].transform(lambda p: multipletests(p, method="holm")[1])
    pd.DataFrame(gate).to_csv(R / "summary_gate.csv", index=False); pd.DataFrame(rates).to_csv(R / "summary_rates.csv", index=False); T.to_csv(R / "summary_tests.csv", index=False)
    print(pd.DataFrame(gate).to_string(index=False, float_format="%.3f"))
    print("\nflag rates at 0.5 (%)"); r = pd.DataFrame(rates); r = r[r.threshold == "0.5"]
    print((100 * r.pivot_table(index=["level", "gain", "detector"], columns="cond", values="rate"))[[c for c in M.CONDS if c in set(r.cond)]].round(0).to_string())


if __name__ == "__main__":
    main()
