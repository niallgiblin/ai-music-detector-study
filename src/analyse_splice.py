"""Question 2: the Splice Variation pairs, analysed as fixed in STAGE_D_PROTOCOL.md before they were scored.

    .venv/bin/python src/pairs.py data/splice/original data/splice/variation --out-prefix splice
    .venv/bin/python src/analyse_splice.py

Reads results/scores_splice.csv. Writes, in results/:
    splice_tests.csv      main analysis, and the repeat without pairs whose original looks suspicious: McNemar with Holm within each context
    splice_groups.csv     share flagged per instrument: described, not tested
    splice_traces.csv     what WhyFlagged calls the regular pattern in each file, alone and in the mix
"""
import pathlib, re, sys
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import material as M, analyse as A

R = ROOT / "results"
NINE = ["spec_a5_mean", "spec_g5_mean", "spec_a120", "spec_g120", "fourier_codec", "fourier_sonics", "cepstral_codec", "lofcz", "ast60"]
DET = NINE + ["wf_decoder_comb"]
VOCAL = r"vocal|vox"
DRUMS = r"drum|break"
KEYS = r"piano|organ|keyz|clavinet|OS_LLS_82"


def instrument(name):
    for label, pattern in (("vocals", VOCAL), ("drums", DRUMS), ("keys", KEYS)):
        if re.search(pattern, name, re.I): return label
    return "guitar"


def tests(d, label):
    rows = []
    for ctx, g in d.groupby("context", sort=False):
        rng = np.random.default_rng(M.SEED); part = []
        for c in DET:
            w = g.pivot(index="item", columns="side", values=c)
            part.append(dict(analysis=label, context=ctx, detector=c, **A.compare(w["after"].values, w["before"].values, .5, rng, n_family=1)))
        for r, p in zip(part, multipletests([r["p_mcnemar"] for r in part], method="holm")[1]): r["p_holm"] = p
        rows += part
    return rows


def main():
    d = pd.read_csv(R / "scores_splice.csv"); d["instrument"] = d["item"].map(instrument)
    solo = d[(d.context == "solo") & (d.side == "before")].set_index("item")
    odd = solo.index[(solo[NINE] > .5).any(axis=1) | (solo.wf_decoder_comb > .5)]
    out = pd.DataFrame(tests(d, "main") + tests(d[~d["item"].isin(odd)], "without suspicious originals"))
    out.to_csv(R / "splice_tests.csv", index=False)

    long = d.melt(["context", "item", "side", "instrument"], DET, "detector", "score"); long["flagged"] = long.score > .5
    groups = long.pivot_table(index=["context", "detector", "instrument"], columns="side", values="flagged", aggfunc="mean")
    groups["n"] = long[long.side == "after"].groupby(["context", "detector", "instrument"]).size(); groups.reset_index().to_csv(R / "splice_groups.csv", index=False)
    traces = d.groupby(["context", "side", "wf_comb_label"]).agg(n=("item", "size"), median_hz=("wf_comb_hz", "median")).reset_index(); traces.to_csv(R / "splice_traces.csv", index=False)

    show = ["context", "detector", "n", "ctrl_rate", "test_rate", "only_test", "only_ctrl", "diff", "lo", "hi", "p_mcnemar", "p_holm", "logit_shift"]
    for label, g in out.groupby("analysis", sort=False): print(f"\n{label}\n" + g[show].to_string(index=False, float_format="%.3f"))
    print(f"\nSuspicious originals: {len(odd)}\n" + solo.loc[odd, NINE + ["wf_comb_label"]].round(2).to_string())
    print("\n" + traces.to_string(index=False)); print("\nPairs per instrument", solo.instrument.value_counts().to_dict())
    print("\nSolo, share flagged (original / Variation)")
    s = groups.loc["solo"].reset_index(); s["v"] = [f"{b:.0%} / {a:.0%}" for a, b in zip(s.after, s.before)]
    print(s.pivot(index="detector", columns="instrument", values="v").reindex(DET).to_string())


if __name__ == "__main__": main()
