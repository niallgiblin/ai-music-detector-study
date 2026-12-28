"""Question 2 (& Question 3 in-mix): score paired before/after samples (e.g. Splice originals vs Splice Variations)
across all 9 study detectors plus WhyFlagged physical comb & format diagnostics, both solo and placed inside human mixes.

Folder layout:
    data/splice/original/<name>.wav
    data/splice/variation/<name>.wav      (same filename or stem, or <stem>_variation.wav)

Run:
    .venv/bin/python src/pairs.py data/splice/original data/splice/variation
    .venv/bin/python src/pairs.py data/splice/original data/splice/variation --solo-only   # skip in-mix test
    .venv/bin/python src/pairs.py data/splice/original data/splice/variation --no-ast      # skip slow 60 s AST model

Both files of a pair are cut to the length of the shorter one, from the start, because length alone changes what can be detected.
src/collect_splice.py fills the variation folder from the Splice plugin.

Writes results/scores_pairs.csv and results/summary_pairs.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import argparse, pathlib, re, sys
import numpy as np, pandas as pd, soxr
from statsmodels.stats.multitest import multipletests

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))

import material as M, detectors as D, cepstral as C, analyse as A, stage_b_score as SB
from whyflagged import diagnostics as WF

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aif", ".aiff"}


def loop_to(x, min_samples):
    return np.tile(x, int(np.ceil(min_samples / len(x))))[:min_samples] if len(x) < min_samples else x


def match_pairs(dir_a: pathlib.Path, dir_b: pathlib.Path):
    """Match files in dir_a and dir_b by exact name, exact stem, or stem after stripping _variation/-variation/_var."""
    files_a = {p.name: p for p in sorted(dir_a.iterdir()) if p.is_file() and p.suffix.lower() in AUDIO_EXTS}
    files_b = {p.name: p for p in sorted(dir_b.iterdir()) if p.is_file() and p.suffix.lower() in AUDIO_EXTS}
    stems_b = {}
    for p in files_b.values():
        stems_b.setdefault(p.stem.lower(), p)
        cleaned = re.sub(r"([_-](variation|var|ai|gen)(\d*)?)$", "", p.stem, flags=re.IGNORECASE).lower()
        stems_b.setdefault(cleaned, p)
    pairs = []
    used_b = set()
    for name_a, pa in files_a.items():
        pb = files_b.get(name_a) or stems_b.get(pa.stem.lower())
        if pb is not None and pb not in used_b:
            pairs.append((pa.stem, pa, pb))
            used_b.add(pb)
    return pairs


def load_mono_44k(path: pathlib.Path):
    raw, sr, fmt = WF.load(path)
    mono = raw.mean(1).astype(np.float32)
    if sr != M.SR:
        mono = soxr.resample(mono, sr, M.SR, quality="VHQ")
    return raw, sr, mono


def same_length(a, b):
    """Cut two (raw, rate, mono) files to the length of the shorter one, from the start. Returns both, and the seconds cut."""
    sec = [len(raw) / sr for raw, sr, _ in (a, b)]; n = min(sec)
    cut = [(raw[:int(round(n * sr))], sr, mono[:int(round(n * M.SR))]) for raw, sr, mono in (a, b)]
    return cut[0], cut[1], max(sec) - n


def score_array(x44: np.ndarray, raw_for_wf=None, raw_sr=M.SR, run_ast=True, dev="mps"):
    """Score a mono 44.1 kHz signal on all 9 detectors + WhyFlagged."""
    x44 = np.asarray(x44, np.float32)
    if len(x44) < int(0.25 * M.SR):
        x44 = np.pad(x44, (0, int(0.25 * M.SR) - len(x44)))
    short_5s = len(x44) < 5 * M.SR
    x_eval = M.normalise(loop_to(x44, 5 * M.SR))

    x16 = soxr.resample(x_eval, M.SR, 16000, quality="VHQ")
    m16, _ = D.to_sonics_format(x_eval)
    f44, _ = D.fingerprint(x_eval, *D.BANDS["fourier_codec"])
    f16, _ = D.fingerprint(m16, *D.BANDS["fourier_sonics"])

    out = dict(
        seconds=round(len(x44) / M.SR, 3),
        looped_to_5s=bool(short_5s),
        fourier_codec=D.fourier_score("fourier_codec", f44),
        fourier_sonics=D.fourier_score("fourier_sonics", f16),
        cepstral_codec=C.cepstral_score_fp("cepstral_codec", f44)[0],
        lofcz=SB.lofcz(x16),
    )
    for n in ("spec_a5", "spec_g5"):
        out[n + "_mean"] = float(D.spec_scores(n, loop_to(m16, 5 * 16000), dev).mean())
    for n in ("spec_a120", "spec_g120"):
        out[n] = float(D.spec_scores(n, loop_to(m16, 120 * 16000), dev)[0])
    if run_ast:
        n60 = 60 * 16000
        x60 = loop_to(x16, n60)
        i0 = max(0, (len(x60) - n60) // 2)
        out["ast60"] = SB.ast60(x60[i0: i0 + n60])

    # WhyFlagged physical measurements (on raw signal for solo files, or normalised mix array for mixes)
    wf_sig = raw_for_wf if raw_for_wf is not None else loop_to(x44, 5 * M.SR)[:, None]
    wf_m = WF.measure(wf_sig if wf_sig.shape[0] >= 5 * raw_sr else loop_to(wf_sig.mean(1), 5 * raw_sr)[:, None], raw_sr)
    comb = wf_m.get("comb") or {}
    cut = wf_m.get("cutoff") or {}
    out["wf_comb_label"] = comb.get("label", "unmeasured")
    out["wf_decoder_comb"] = float(comb.get("label") in WF.LABELS.values())
    out["wf_comb_hz"] = float(comb.get("spacing_hz", 0.0))
    out["wf_z_decoder"] = float(comb.get("z_decoder", 0.0))
    out["wf_cutoff_hz"] = float(cut.get("hz", np.nan)) if cut else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description="Score paired before/after samples (e.g. Splice originals vs Variations).")
    ap.add_argument("before_dir", type=pathlib.Path, help="Folder of original human samples")
    ap.add_argument("after_dir", type=pathlib.Path, help="Folder of processed / Variation samples")
    ap.add_argument("--solo-only", action="store_true", help="Skip placing pairs into 30 s MUSDB human backing mixes")
    ap.add_argument("--no-ast", action="store_true", help="Skip the 60 s AST model for faster scoring")
    ap.add_argument("--mix-level-lu", type=float, default=-6.0, help="Sample loudness relative to human backing (default: -6 LU)")
    ap.add_argument("--out-prefix", default="pairs", help="Output CSV suffix: results/scores_<prefix>.csv")
    args = ap.parse_args()

    if not args.before_dir.is_dir() or not args.after_dir.is_dir():
        sys.exit(f"Both folders must exist: {args.before_dir} , {args.after_dir}")
    pairs = match_pairs(args.before_dir, args.after_dir)
    if not pairs:
        sys.exit(f"No matching audio file pairs found between {args.before_dir} and {args.after_dir}")

    has_musdb = (M.DATA / "musdb").is_dir() and len(M.songs("musdb")) > 0
    do_mixes = (not args.solo_only) and has_musdb
    musdb_songs = M.songs("musdb") if do_mixes else []
    print(f"Matched {len(pairs)} pairs | in-mix test ({args.mix_level_lu:+.0f} LU): {'ON' if do_mixes else 'OFF'} | AST-60s: {'OFF' if args.no_ast else 'ON'}", flush=True)

    rows, n_cut = [], 0
    for idx, (item, pa, pb) in enumerate(pairs):
        (raw_a, sr_a, xa), (raw_b, sr_b, xb), cut_s = same_length(load_mono_44k(pa), load_mono_44k(pb))
        n_cut += cut_s > .05
        rows.append(dict(context="solo", item=item, side="before", file=pa.name, **score_array(xa, raw_a, sr_a, not args.no_ast)))
        rows.append(dict(context="solo", item=item, side="after", file=pb.name, **score_array(xb, raw_b, sr_b, not args.no_ast)))

        if do_mixes:
            song = musdb_songs[idx % len(musdb_songs)]
            back30 = M.normalise(M.backing(song)[45 * M.SR: 75 * M.SR])
            scale = 10 ** (args.mix_level_lu / 20.0)
            for side, xs, fn in (("before", xa, pa.name), ("after", xb, pb.name)):
                stem30 = M.normalise(loop_to(xs, 30 * M.SR)[:30 * M.SR])
                mix30 = M.normalise(back30 + stem30 * scale)
                rows.append(dict(context=f"in_mix_{args.mix_level_lu:+.0f}LU", item=item, backing_song=song, side=side, file=fn,
                                 **score_array(mix30, None, M.SR, not args.no_ast)))
        if (idx + 1) % 10 == 0 or idx + 1 == len(pairs):
            print(f"Scored {idx + 1}/{len(pairs)} pairs", flush=True)

    print(f"Cut the longer file to the shorter one's length in {n_cut} of {len(pairs)} pairs", flush=True)

    df = pd.DataFrame(rows)
    scores_path = M.ROOT / "results" / f"scores_{args.out_prefix}.csv"
    df.to_csv(scores_path, index=False)

    det_cols = [c for c in ("spec_a5_mean", "spec_g5_mean", "spec_a120", "spec_g120",
                            "fourier_codec", "fourier_sonics", "cepstral_codec", "lofcz", "ast60", "wf_decoder_comb")
                if c in df.columns]
    rng = np.random.default_rng(M.SEED)
    sum_rows = []
    for ctx, g in df.groupby("context", sort=False):
        ctx_rows = []
        for col in det_cols:
            w = g.pivot(index="item", columns="side", values=col).dropna()
            ctx_rows.append(dict(context=ctx, detector=col, **A.compare(w["after"].values, w["before"].values, 0.5, rng, n_family=1)))
        p_holm = multipletests([r["p_mcnemar"] for r in ctx_rows], method="holm")[1]
        for r, ph in zip(ctx_rows, p_holm):
            r["p_mcnemar_holm"] = float(ph)
        sum_rows.extend(ctx_rows)

    out = pd.DataFrame(sum_rows)
    sum_path = M.ROOT / "results" / f"summary_{args.out_prefix}.csv"
    out.to_csv(sum_path, index=False)
    cols_show = ["context", "detector", "n", "ctrl_rate", "test_rate", "only_test", "only_ctrl", "diff", "lo", "hi", "p_mcnemar_holm"]
    print("\n" + out[cols_show].to_string(index=False, float_format="%.3f"))
    print(f"\nSaved {scores_path} and {sum_path}")


if __name__ == "__main__":
    main()
