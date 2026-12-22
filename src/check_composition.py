"""Exploratory checks on the composition pre-check: can the score react, and does a classifier on simple note statistics do better?"""
import json, pathlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]; R = ROOT / "results"; rng = np.random.default_rng(20261221); out = []
d = pd.read_csv(R / "composition_scores.csv"); pairs = json.loads((ROOT / "data/composition/pairs.json").read_text())
cut = json.loads((ROOT / "data/composition/cutoff.json").read_text())["cutoff"]


def auc_ci(y, s, g):
    """AUC with a bootstrap over pairs, so that twins stay together."""
    ids = np.unique(g); where = {i: np.flatnonzero(g == i) for i in ids}; b = []
    for _ in range(2000):
        i = np.concatenate([where[k] for k in rng.choice(ids, len(ids))])
        if len(set(y[i])) == 2: b.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), *np.percentile(b, [2.5, 97.5])


def add(check, detector, subset, n, value, lo=np.nan, hi=np.nan, p=np.nan): out.append(dict(check=check, detector=detector, subset=subset, n=n, value=value, lo=lo, hi=hi, p=p))


for m in ("self", "other"):
    w = d[d.model == m].pivot(index="pair", columns="who", values="ll")
    for a, b, name in (("human", "shuffled", "human above its pitch-shuffled copy (share of pairs)"), ("ai", "human", "AI above its human twin (share of pairs)")):
        k = int((w[a] > w[b]).sum()); ci = stats.binomtest(k, len(w)).proportion_ci(method="wilson"); add(name, m, "all", len(w), k / len(w), ci.low, ci.high, stats.wilcoxon(w[a] - w[b]).pvalue)


def features(n):
    t = np.array([x[0] for x in n]); on = np.unique(np.round(t, 2)); gap = np.diff(np.r_[5, on, 20]); p = np.array([x[2] for x in n]); du = np.array([x[1] - x[0] for x in n]); st = np.diff(p)
    grams = [tuple(st[i:i + 3]) for i in range(len(st) - 2)]
    return dict(notes=len(n), onsets=len(on), longest_gap=gap.max(), gap_cv=gap.std() / gap.mean(),
                chord=len(n) / len(on), dur=np.log(np.median(du) + .01), dur_sd=du.std(), pitch=p.mean(), pitch_sd=p.std(), distinct=len(set(p)) / len(p), leap=np.abs(st).mean(), repeats=1 - len(set(grams)) / max(1, len(grams)),
                gap_kinds=len(set(np.round(gap, 1))) / len(gap))


F = pd.DataFrame([dict(pair=i, who=w, **features(p[w])) for i, p in enumerate(pairs) for w in ("human", "ai")]); wide = d[d.who != "shuffled"].pivot(index=["pair", "who"], columns="model", values=["ll_time", "ll_dur", "ll_note"])
wide.columns = ["_".join(c) for c in wide.columns]; F = F.merge(wide.reset_index(), on=["pair", "who"]).merge(d[d.model == "self"][["pair", "who", "commonness"]], on=["pair", "who"])
y, g = (F.who == "ai").values, F.pair.values; density = ["notes", "onsets", "longest_gap", "gap_cv", "gap_kinds"]; style = ["chord", "dur", "dur_sd", "pitch", "pitch_sd", "distinct", "leap", "repeats", "commonness"]; lls = list(wide.columns)
for name, cols in (("note statistics", density + style), ("note statistics without density", style), ("likelihood split by token type", lls), ("everything", density + style + lls)):
    s = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)), F[cols], y, groups=g, cv=GroupKFold(10), method="predict_proba")[:, 1]
    for subset, k in (("all", np.ones(len(F), bool)), ("distinctive", (F.commonness < cut).values), ("common", (F.commonness >= cut).values)): add("classifier AUC", name, subset, int(k.sum()), *auc_ci(y[k], s[k], g[k]))
for c in density + style: add("single feature AUC", c, "all", len(F), *auc_ci(y, F[c].values, g))
for c in ("notes", "longest_gap", "commonness"):
    w = F.pivot(index="pair", columns="who", values=c); add(f"median {c}: AI", "", "all", len(w), w.ai.median()); add(f"median {c}: human", "", "all", len(w), w.human.median(), p=stats.wilcoxon(w.ai - w.human).pvalue)
add("parts with a pause over 1 s: AI", "", "all", len(pairs), (F[F.who == "ai"].longest_gap > 1.05).mean()); add("parts with a pause over 1 s: human", "", "all", len(pairs), (F[F.who == "human"].longest_gap > 1.05).mean())
add("sequences longer than the model context", "", "all", int((d.model == "self").sum()), d[d.model == "self"].cut.mean())
o = pd.DataFrame(out); o.to_csv(R / "check_composition.csv", index=False); print(o.to_string(index=False, float_format="%.3f")); print("check DONE")
