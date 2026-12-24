"""Stage D statistical analysis (STAGE_D_PROTOCOL.md).
Reads results/stage_d/*.csv (and Stage B controls results/stage_b/controls* for the quality gate & 2024 baselines).

Writes:
  results/stage_d_gate.csv
  results/stage_d_tests.csv
  results/stage_d_rates.csv
  results/stage_d_attribution.csv
  results/stage_d_modern.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import pathlib, sys
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import material as M, detectors as D, cepstral as C, analyse as A

R = M.ROOT / "results"
SB_DIR = R / "stage_b"
SD_DIR = R / "stage_d"

DET = {
    "spec_a120": "SpecTTTra alpha 120 s",
    "spec_g120": "SpecTTTra gamma 120 s",
    "spec_a5_mean": "SpecTTTra alpha 5 s",
    "spec_g5_mean": "SpecTTTra gamma 5 s",
    "fourier_codec": "Fourier, fitted on a codec",
    "fourier_sonics": "Fourier, fitted on Suno/Udio",
    "cepstral_codec": "Shift-invariant, fitted on a codec",
    "lofcz": "lofcz (published)",
    "ast60": "AST 60 s (published)",
    "wf_decoder_comb": "WhyFlagged decoder comb",
}

NOMP3_DET = [
    "spec_a120_nomp3",
    "spec_g120_nomp3",
    "spec_a5_nomp3_mean",
    "spec_g5_nomp3_mean",
    "fourier_sonics_nomp3",
    "lofcz_mp3",
]

PAIRS = {
    "master": [
        ("matchering_human", "untouched"),
        ("matchering_suno", "untouched"),
        ("ott_loud", "untouched"),
    ],
    "pitch": [
        ("melodyne_natural_vocal", "true_vocal"),
        ("autotune_hard_vocal", "true_vocal"),
        ("melodyne_natural_mix", "true_mix"),
        ("autotune_hard_mix", "true_mix"),
    ],
}
LONG = ("master",)


def _load_merged(folder: pathlib.Path, w: str):
    if not (folder / f"{w}_cpu.csv").exists():
        return None
    d = pd.read_csv(folder / f"{w}_cpu.csv")
    d["row"] = np.arange(len(d))
    d["item"] = d["item"].astype(str)
    for part in ("spec", "ast"):
        p = folder / f"{w}_{part}.csv"
        if p.exists():
            q = pd.read_csv(p)
            q["item"] = q["item"].astype(str)
            d = d.merge(q, on=["cond", "item"], how="left")
    if "wf_decoder_comb" not in d and "comb" in d:
        d["wf_decoder_comb"] = d["comb"].isin(["encodec_family", "upsampler_44k1", "suno_family"]).astype(float)
    return d


def gate():
    m = np.load(M.DATA / "fp/codec_songs.npz")
    X, meta = m["X"], m["meta"]
    te = meta[:, 0] == "test"
    rows = []
    for level, w in (("120 s", "controls120"), ("30 s", "controls30")):
        d = _load_merged(SB_DIR, w)
        if d is None:
            continue
        ai = d.cond == "ai_sonics"
        for k in DET:
            if k in ("fourier_codec", "cepstral_codec"):
                f = (lambda x: D.fourier_score("fourier_codec", x)) if k == "fourier_codec" else (lambda x: C.cepstral_score_fp("cepstral_codec", x)[0])
                a, h = (np.array([f(x) for x in X[te & (meta[:, 2] == t)]]) for t in ("encodec", "real"))
            elif k == "wf_decoder_comb":
                # WhyFlagged is a physical decoder-comb detector, not a general Suno classifier; its positive gate is codec audio, reported separately.
                a, h = d.loc[ai, k].dropna().values, d.loc[~ai, k].dropna().values
                rows.append(dict(level=level, detector=k, n_ai=len(a), n_human=len(h),
                                 ai_flagged=(a > 0.5).mean(), human_flagged=(h > 0.5).mean(),
                                 passed=bool((h > 0.5).mean() <= 0.10)))
                continue
            elif k in d and d[k].notna().any():
                a, h = d.loc[ai, k].dropna().values, d.loc[~ai, k].dropna().values
            else:
                continue
            rows.append(dict(
                level=level, detector=k, n_ai=len(a), n_human=len(h),
                ai_flagged=(a > 0.5).mean(), human_flagged=(h > 0.5).mean(),
                passed=bool((a > 0.5).mean() >= 0.80 and (h > 0.5).mean() <= 0.10),
            ))
    return pd.DataFrame(rows)


def paired_tests(G: pd.DataFrame):
    ok = {(g.level, g.detector): g.passed for g in G.itertuples()}
    rng = np.random.default_rng(M.SEED)
    T, Q = [], []
    for w, pairs in PAIRS.items():
        d = _load_merged(SD_DIR, w)
        if d is None:
            continue
        for k in DET:
            if k not in d or d[k].isna().all():
                continue
            p = d.pivot_table(index="item", columns="cond", values=k, sort=False)
            for c in p.columns:
                vals = p[c].dropna()
                lo, hi = A.wilson(int((vals > 0.5).sum()), len(vals))
                Q.append(dict(set=w, cond=c, detector=k, n=len(vals),
                              flagged=(vals > 0.5).mean(), lo=lo, hi=hi, median=vals.median()))
            fam = []
            for t, c in pairs:
                if t in p and c in p:
                    q = p[[t, c]].dropna()
                    fam.append(dict(
                        set=w, test=t, control=c, detector=k,
                        gate=ok.get(("120 s" if w in LONG else "30 s", k), False),
                        **A.compare(q[t].values, q[c].values, 0.5, rng, len(pairs)),
                    ))
            if fam:
                p_h = multipletests([f["p_mcnemar"] for f in fam], method="holm")[1]
                p_sh = multipletests([f["p_wilcoxon"] for f in fam], method="holm")[1]
                for f, h1, h2 in zip(fam, p_h, p_sh):
                    f.update(p_holm=float(h1), p_shift_holm=float(h2))
            T.extend(fam)
    return pd.DataFrame(T), pd.DataFrame(Q)


def attribution():
    rows = []
    for w in ("master", "pitch", "modern_gen", "modern_gen30"):
        d = _load_merged(SD_DIR, w)
        if d is None:
            continue
        for c, g in d.groupby("cond", sort=False):
            has_cut = g["cutoff_hz"].notna() if "cutoff_hz" in g else pd.Series(False, index=g.index)
            cut_16k5 = (g["cutoff_hz"] <= 16500.0) if "cutoff_hz" in g else pd.Series(False, index=g.index)
            rows.append(dict(
                set=w, cond=c, n=len(g),
                **{l: (g.comb == l).mean() for l in ("none", "hardware", "unidentified", "upsampler_44k1", "encodec_family")},
                decoder_any=g.comb.isin(["upsampler_44k1", "encodec_family", "suno_family"]).mean(),
                median_z_decoder=g.z_decoder.median(),
                median_z_other=g.z_other.median(),
                cutoff_any=has_cut.mean(),
                cutoff_le_16k5=cut_16k5.mean(),
                median_cutoff_hz=g.loc[has_cut, "cutoff_hz"].median() if has_cut.any() else np.nan,
            ))
    return pd.DataFrame(rows)


def modern_generations():
    meta_s = pd.read_csv(M.DATA / "meta" / "sonics_selected.csv").set_index("filename")
    rows = []

    def add_group(window_label, group_name, era, df_sub, cols):
        for col in cols:
            if col not in df_sub or df_sub[col].isna().all():
                continue
            v = df_sub[col].dropna().values
            k_pos = int((v > 0.5).sum())
            lo, hi = A.wilson(k_pos, len(v))
            rows.append(dict(
                window=window_label, era=era, generator=group_name, detector=col,
                n=len(v), flagged=k_pos, rate=k_pos / len(v), lo=lo, hi=hi, median=float(np.median(v)),
            ))

    # 2024 SONICS baselines + human controls
    for win_lbl, sb_name in (("120 s", "controls120"), ("30 s", "controls30")):
        dc = _load_merged(SB_DIR, sb_name)
        if dc is None:
            continue
        ai = dc[dc.cond == "ai_sonics"].copy()
        ai["alg"] = ai["item"].map(meta_s["algorithm"])
        for alg, g in ai.groupby("alg"):
            add_group(win_lbl, f"2024_{alg}", "2024_sonics", g, list(DET.keys()) + ["lofcz_mp3"])
        add_group(win_lbl, "2024_all_sonics_ai", "2024_sonics", ai, list(DET.keys()) + ["lofcz_mp3"])
        for h_cond in ("human_fma", "human_musdb"):
            gh = dc[dc.cond == h_cond]
            if len(gh):
                add_group(win_lbl, h_cond, "human_control", gh, list(DET.keys()) + ["lofcz_mp3"])

    # 2025-2026 modern generators
    for win_lbl, sd_name in (("120 s", "modern_gen"), ("30 s", "modern_gen30")):
        dm = _load_merged(SD_DIR, sd_name)
        if dm is None:
            continue
        for c, g in dm.groupby("cond", sort=False):
            add_group(win_lbl, c, "2025_2026_modern", g, list(DET.keys()) + NOMP3_DET)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 400)
    fmt = dict(index=False, float_format="%.3f")

    G = gate()
    G.to_csv(R / "stage_d_gate.csv", index=False)
    print("=== QUALITY GATE ===")
    print(G.to_string(**fmt))

    T, Q = paired_tests(G)
    if len(T):
        T.to_csv(R / "stage_d_tests.csv", index=False)
        Q.to_csv(R / "stage_d_rates.csv", index=False)
        print("\n=== PAIRED PRODUCER-TOOL TESTS ===")
        cols = ["set", "test", "detector", "gate", "n", "ctrl_rate", "test_rate", "diff", "lo", "hi", "p_holm", "logit_shift", "p_shift_holm"]
        print(T[cols].to_string(**fmt))

    att = attribution()
    if len(att):
        att.to_csv(R / "stage_d_attribution.csv", index=False)
        print("\n=== WHYFLAGGED ATTRIBUTION & CUTOFFS ===")
        print(att.to_string(**fmt))

    mod = modern_generations()
    if len(mod):
        mod.to_csv(R / "stage_d_modern.csv", index=False)
        print("\n=== MODERN GENERATORS (120 s & 30 s) ===")
        piv = mod[mod.detector.isin(list(DET.keys()))].pivot_table(
            index=["window", "era", "generator"], columns="detector", values="rate", sort=False
        )
        print((100 * piv).round(1).to_string())
