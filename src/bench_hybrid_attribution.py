"""Stage A Benchmark 2: Physical Comb Source Attribution & Hybrid Human-AI Song Time Localization.

Part 1 (Attribution): Evaluates 4-class physical comb attribution (`clean_human`, `hardware_hum_clock`,
  `stem_separator`, `neural_codec_vocoder`) across FMA human songs, MUSDB human mixes, EGDB dry DI / Emissary / NAM
  guitar (with 60 Hz mains + 2 kHz USB clock combs), HTDemucs separated stems, EnCodec, and MusicGen.
Part 2 (Hybrid Localization): Constructs 120 s human MUSDB+guitar mixes containing a 20-30 s neural-codec or
  MusicGen AI guitar insert (45-75 s or 45-65 s, at 0 LU and -6 LU), plus a pure-human NAM insert control, and
  evaluates window-level time localization (4 s windows, 2 s hop) for Cepstral Short-Window vs SpecTTTra 5 s.
Writes results/stage_a_attribution.csv, results/stage_a_hybrid_localization.csv, results/stage_a_hybrid_traces.npz.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import time
import numpy as np, pandas as pd, soundfile as sf
from sklearn.metrics import roc_auc_score
import material as M, detectors as D, cepstral as C


def run_attribution():
    _, f44 = D.fingerprint(np.zeros(44100 * 2, np.float32), *D.BANDS["fourier_codec"])
    sets = []

    # 1. Held-out FMA human vs EnCodec songs
    d_cod = np.load(M.DATA / "fp/codec_songs.npz"); Xc, mc = d_cod["X"], d_cod["meta"]
    sets.append(("FMA human songs (30 s)", "clean_human", Xc[(mc[:, 0] == "test") & (mc[:, 2] == "real")]))
    sets.append(("FMA through EnCodec 48k", "neural_codec_vocoder", Xc[(mc[:, 0] == "test") & (mc[:, 2] == "encodec")]))

    # 2. MUSDB true human mixes vs HTDemucs separated stems
    s_dm = pd.read_csv(M.ROOT / "results/scores_demucs.csv"); X_dm = np.load(M.DATA / "fp/demucs.npz")["fourier_codec"]
    sets.append(("MUSDB human mixes (120 s)", "clean_human", X_dm[(s_dm.cond == "true_mix").values]))
    sets.append(("HTDemucs separated vocals", "stem_separator", X_dm[(s_dm.cond == "sep_vocals").values]))
    sets.append(("HTDemucs separated backing", "stem_separator", X_dm[(s_dm.cond == "sep_novocals").values]))

    # 3. Guitar clips: Dry DI, Conventional, NAM (all carry EGDB 60 Hz mains + 2 kHz USB noise) vs EnCodec guitar
    s_cl = pd.read_csv(M.ROOT / "results/scores_clips.csv"); X_cl = np.load(M.DATA / "fp/clips.npz")["fourier_codec"]
    for c, lbl in (("di", "Dry DI guitar (EGDB)"), ("conv_crunch", "Conventional amp guitar"), ("nam_crunch", "NAM neural amp guitar")):
        sets.append((lbl, "human_or_hw", X_cl[(s_cl.cond == c).values]))
    sets.append(("Guitar through EnCodec 48k", "neural_codec_vocoder", X_cl[(s_cl.cond == "codec_encodec").values]))

    # 4. MusicGen-small AI guitar continuations vs true human guitar continuations
    s_gn = pd.read_csv(M.ROOT / "results/scores_gen.csv"); X_gn = np.load(M.DATA / "fp/gen.npz")["fourier_codec"]
    sets.append(("MusicGen human guitar prompt", "human_or_hw", X_gn[(s_gn.cond == "human").values]))
    sets.append(("MusicGen AI-generated guitar", "neural_codec_vocoder", X_gn[(s_gn.cond == "generated").values]))

    rows = []
    classes = ("clean_human", "hardware_hum_clock", "stem_separator", "neural_codec_vocoder")
    for name, expected, X in sets:
        preds = [C.attribute_spectrum(fp, f44) for fp in X]
        counts = {k: sum(p["label"] == k for p in preds) / len(preds) for k in classes}
        false_ai = counts["neural_codec_vocoder"] if expected != "neural_codec_vocoder" else np.nan
        rows.append(dict(population=name, expected=expected, n=len(X),
                         **{f"pred_{k}": counts[k] for k in classes},
                         false_ai_rate=false_ai,
                         median_z_vocoder=float(np.median([p["z_vocoder"] for p in preds])),
                         median_z_separator=float(np.median([p["z_separator"] for p in preds])),
                         median_z_hardware=float(np.median([p["z_hardware"] for p in preds]))))
    df = pd.DataFrame(rows)
    df.to_csv(M.ROOT / "results/stage_a_attribution.csv", index=False)
    print("=== PART 1: 4-CLASS PHYSICAL SOURCE ATTRIBUTION ===")
    print(df[["population", "n", "pred_clean_human", "pred_hardware_hum_clock", "pred_stem_separator", "pred_neural_codec_vocoder"]].to_string(index=False, float_format="%.3f"))
    return df


def splice_insert(base_stem, insert_stem, t0_s, t1_s, sr=M.SR, fade_ms=40):
    """Splice `insert_stem` into `base_stem` over [t0_s, t1_s] with raised-cosine crossfades."""
    y = base_stem.copy()
    i0, i1 = int(t0_s * sr), int(t1_s * sr)
    seg = insert_stem[:i1 - i0]
    if len(seg) < i1 - i0:
        seg = np.tile(seg, int(np.ceil((i1 - i0) / len(seg))))[:i1 - i0]
    nf = int(fade_ms * 0.001 * sr)
    fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nf, dtype=np.float32))
    y[i0: i0 + nf] = y[i0: i0 + nf] * (1 - fade) + seg[:nf] * fade
    y[i0 + nf: i1 - nf] = seg[nf: len(seg) - nf]
    y[i1 - nf: i1] = seg[-nf:] * (1 - fade) + y[i1 - nf: i1] * fade
    return y


def run_hybrid_localization():
    if not (C.MODELS / "cepstral_codec_sw4.npz").exists():
        import score as SC, build as B
        _, f44 = D.fingerprint(np.zeros(44100 * 2, np.float32), *D.BANDS["fourier_codec"])
        tr_fma = sorted((M.DATA / "fma/train").glob("*.mp3"))[:48]
        raw_xs = [SC.load_song(str(p), 20)[0] for p in tr_fma]
        enc_xs = [M.normalise(y) for y in B.roundtrip("encodec", raw_xs)]
        X_sw, y_sw = [], []
        for rx, ex in zip(raw_xs, enc_xs):
            for s0 in (2, 8, 14):
                for is_ai, arr in ((False, rx), (True, ex)):
                    X_sw.append(D.fingerprint(arr[s0 * M.SR: (s0 + 4) * M.SR], *D.BANDS["fourier_codec"])[0]); y_sw.append(is_ai)
        C.fit_cepstral_model("cepstral_codec_sw4", np.stack(X_sw), np.array(y_sw), f44, n_clusters=3, df_min=40.0, df_max=2500.0)
    songs = M.songs("musdb")[:40]
    gen_files = sorted((M.DATA / "final_gen/generated").glob("*.wav"))
    n_med = len(M.medley_plan())
    rows = []
    traces = {}

    for cond_name, t0_s, t1_s in (("hybrid_encodec", 45.0, 75.0), ("hybrid_musicgen", 45.0, 65.0), ("control_nam_insert", 45.0, 75.0)):
        for lv in (0, -6):
            cep_aucs, spg_aucs, spa_aucs = [], [], []
            cep_traces, spg_traces = [], []
            centers_ref = None
            for j, song in enumerate(songs):
                back = M.backing(song)
                base_g = M.medley("conv_crunch", j % n_med)
                if cond_name == "hybrid_encodec":
                    ins_g = M.medley("codec_encodec", j % n_med)[int(t0_s * M.SR): int(t1_s * M.SR)]
                elif cond_name == "hybrid_musicgen":
                    ins_g = M.normalise(sf.read(gen_files[j % len(gen_files)], dtype="float32")[0])
                else:
                    ins_g = M.medley("nam_crunch", j % n_med)[int(t0_s * M.SR): int(t1_s * M.SR)]
                hybrid_g = splice_insert(base_g, ins_g, t0_s, t1_s)
                mix_wav = M.normalise(back + hybrid_g * (10 ** (lv / 20)))

                # 1. Cepstral 4 s sliding tracker (2 s hop -> 59 windows)
                sw = C.sliding_window_scores(mix_wav, M.SR, "cepstral_codec_sw4", "fourier_codec", win_s=4.0, hop_s=2.0)
                c_t, c_p = sw["window_centers_s"], sw["window_scores"]
                centers_ref = c_t
                cep_traces.append(c_p)

                # Ground truth window label: >=50% of the 4 s window overlaps [t0_s, t1_s]
                overlap = np.maximum(0.0, np.minimum(c_t + 2.0, t1_s) - np.maximum(c_t - 2.0, t0_s)) / 4.0
                y_win = overlap >= 0.5

                # 2. SpecTTTra 5 s non-overlapping windows (24 windows across 120 s)
                m16, _ = D.to_sonics_format(mix_wav)
                spg = D.spec_scores("spec_g5", m16, "mps")
                spa = D.spec_scores("spec_a5", m16, "mps")
                sp_t = np.arange(len(spg)) * 5.0 + 2.5
                sp_ov = np.maximum(0.0, np.minimum(sp_t + 2.5, t1_s) - np.maximum(sp_t - 2.5, t0_s)) / 5.0
                y_sp = sp_ov >= 0.5
                spg_traces.append(spg)

                if cond_name != "control_nam_insert":
                    cep_aucs.append(roc_auc_score(y_win, c_p))
                    spg_aucs.append(roc_auc_score(y_sp, spg))
                    spa_aucs.append(roc_auc_score(y_sp, spa))
                else:
                    # For pure-human NAM insert control, record false-alarm rate inside vs outside insert
                    cep_aucs.append(float((c_p[y_win] > 0.5).mean() - (c_p[~y_win] > 0.5).mean()))
                    spg_aucs.append(float((spg[y_sp] > 0.5).mean() - (spg[~y_sp] > 0.5).mean()))
                    spa_aucs.append(float((spa[y_sp] > 0.5).mean() - (spa[~y_sp] > 0.5).mean()))

            cep_mat = np.stack(cep_traces); spg_mat = np.stack(spg_traces)
            traces[f"{cond_name}_{lv}_cep_t"] = centers_ref
            traces[f"{cond_name}_{lv}_cep_p"] = cep_mat
            traces[f"{cond_name}_{lv}_spg_p"] = spg_mat

            ov_mask = (np.maximum(0.0, np.minimum(centers_ref + 2.0, t1_s) - np.maximum(centers_ref - 2.0, t0_s)) / 4.0) >= 0.5
            for det_lbl, vals, in_rate, out_rate in (
                ("cepstral_codec_sw (4s)", cep_aucs, float((cep_mat[:, ov_mask] > 0.5).mean()), float((cep_mat[:, ~ov_mask] > 0.5).mean())),
                ("spec_g5 (5s)", spg_aucs, float((spg_mat[:, (np.arange(24)*5+2.5 >= t0_s) & (np.arange(24)*5+2.5 <= t1_s)] > 0.5).mean()),
                 float((spg_mat[:, ~((np.arange(24)*5+2.5 >= t0_s) & (np.arange(24)*5+2.5 <= t1_s))] > 0.5).mean())),
                ("spec_a5 (5s)", spa_aucs, np.nan, np.nan),
            ):
                rows.append(dict(condition=cond_name, gain_lu=lv, detector=det_lbl, n_songs=len(songs),
                                 metric="within_song_window_AUC" if cond_name != "control_nam_insert" else "nam_insert_excess_flag_rate",
                                 mean_val=float(np.mean(vals)), median_val=float(np.median(vals)),
                                 in_insert_flag_rate=in_rate, outside_insert_flag_rate=out_rate))
            print(f"Hybrid {cond_name:20s} {lv:2d} LU: Cepstral={np.mean(cep_aucs):.3f} | SpecTTTra-g5={np.mean(spg_aucs):.3f} | SpecTTTra-a5={np.mean(spa_aucs):.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(M.ROOT / "results/stage_a_hybrid_localization.csv", index=False)
    np.savez(M.ROOT / "results/stage_a_hybrid_traces.npz", **traces)
    print("\n=== PART 2: HYBRID TIME LOCALIZATION SUMMARY ===")
    print(df.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    t0 = time.time()
    run_attribution()
    run_hybrid_localization()
    print(f"bench_hybrid_attribution DONE in {time.time() - t0:.1f}s", flush=True)
