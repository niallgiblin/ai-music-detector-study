# Stage D: automated mastering, vocal pitch correction, modern generators (2025–2026), and Splice pairs

Stage D closes the remaining producer-tool and generator-generalisation gaps identified after [Stage B](STAGE_B_TOOLCHAIN.md) and [Stage C (`WhyFlagged`)](whyflagged/README.md).
The questions, sample sizes, loudness rules, nine open detectors, frozen `WhyFlagged` engine and five falsifiable predictions were fixed in [STAGE_D_PROTOCOL.md](STAGE_D_PROTOCOL.md) (commit `c066d8f`) before any Stage D audio was downloaded, rendered or scored.

## Answers

| Question | Tested material | Result across 9 open detectors | `WhyFlagged` physical trace |
| --- | --- | --- | --- |
| **1. Automated mastering (`master`)** | 135 full-length (`>=140 s`) human MUSDB mixes mastered via `Matchering 2.0` (to either a human FMA reference or a **Suno v5.5 AI reference**) or aggressive 3-band `OTT + -8 LUFS` loudness limiting | **No significant increase on any detector** (`0 / 27` tests significant after Holm correction). Human-ref `Matchering` and `OTT + -8 LUFS` stay below **+4.1 points** (95% upper bound) on every detector. Suno-ref `Matchering` nudges `SpecTTTra alpha 120s` logits slightly (`+0.53`), adding `+2.2` points (`0% -> 2.2%`, `p_holm = 0.75`) | **0% decoder combs** (`0 / 135` in all three conditions — FIR match-EQ does **not** copy Suno's comb teeth onto human mixes) |
| **2. Vocal pitch correction (`pitch`)** | 49 MUSDB 30 s singing excerpts tuned with `Praat TD-PSOLA` at transparent Melodyne-style settings (`70%` pull, `65%` vibrato kept) and `0 ms` hard chromatic Auto-Tune (`0%` vibrato), bare vocal and full mix | **Yes, on one of nine detectors (corrected 24 Dec 2026).** The first 49 songs only hinted at it (2 flagged before, 7 after hard Auto-Tune in a mix, Holm p = 0.25). A follow-up on 135 songs with 60 s each confirms it for `AST-60s`: 6.7% flagged before, **14.1%** after hard Auto-Tune (p = 0.002) and **11.9%** after natural tuning (p = 0.016). The other eight detectors showed no significant increase in the first 49 songs. [Details](#follow-up-on-more-and-longer-songs-24-dec-2026) | **0% false decoder combs** (`0 / 49` in every condition; hard Auto-Tune raises pitched note combs to `33%` on bare vocals, and `WhyFlagged`'s dominance rule rejects **100%** as musical notes) |
| **3. Modern AI generators (`modern_gen`)** | 190 tracks: **Suno v4.5 (`chirp-auk`, 40)**, **Suno v5 (`chirp-crow`, 40)**, **Suno v5.5 (`chirp-fenix`, 40)**, high-bitrate stereo **Udio (40)**, and local uncompressed **ACE-Step 3.5B WAVs (30)** across 10 genres | **`SpecTTTra` collapses** from `96-100%` on 2024 SONICS to **`0-5%`** on Suno v4.5, **`0%`** on Suno v5, **`5-18%`** on Suno v5.5, **`12-58%`** on modern stereo Udio, and **`10-37%`** on ACE-Step 3.5B. `lofcz` and `fourier_sonics` still catch commercial Suno/Udio (`65-100%` at 120 s) **but drop to `0%` and `3-7%` on ACE-Step 3.5B** | **Catches `100%` (`30 / 30`) of local ACE-Step 3.5B WAVs** (`86.13 Hz` HiFi-GAN grid) **and `92-100%` of 48 kHz Suno v4.5, v5 and v5.5** (`200 Hz` / `400 Hz` codec grid), with **zero retraining** (`0%` on Udio, which uses a non-comb decoder) |
| **4. Paired samples / Splice (`src/pairs.py`)** | Drop-in `(original, variation)` folder scorer | Upgraded to all **9 study detectors + `WhyFlagged`**, evaluated both **solo** and **`-6 LU` inside 30 s human MUSDB mixes** | Reports exact decoder comb family, spacing (`Hz`) and encoder low-pass cutoff (`Hz`) per sample |

All nine open detectors passed the pre-registered quality gate (`>=80%` AI controls, `<=10%` human controls at `120 s` and `30 s`; [stage_d_gate.csv](results/stage_d_gate.csv)). Full tables: [stage_d_tests.csv](results/stage_d_tests.csv), [stage_d_rates.csv](results/stage_d_rates.csv), [stage_d_attribution.csv](results/stage_d_attribution.csv), [stage_d_modern.csv](results/stage_d_modern.csv).

---

## 1 & 2. Automated mastering and vocal pitch correction

![Paired false-flag change across mastering and vocal pitch correction](figures/stage_d_producer_tools.png)

Every item is real human music from MUSDB18-HQ, loudness-normalised to `-14 LUFS` (`-1.0 dBFS` linear peak cap) after processing so loudness itself cannot act as a level confound:

### Automated mastering (`n = 135` full-length 120 s songs)
- **Reference mastering to a human song (`matchering_human`):** `Matchering 2.0` matches RMS, frequency response (smoothed 4,096-tap FIR EQ) and peak limiting to a held-out human FMA track (`000321.mp3`). Across all nine open detectors and `WhyFlagged`, **every pairwise 95% Newcombe upper bound is at or below `+3.5` percentage points** (Bonferroni family-wise upper bounds `<= +4.7` points). On `SpecTTTra gamma 120s`, mastering actually *lowered* human false flags from `5.9%` (`8 / 135`) to `0.7%` (`1 / 135`, `-5.2` points, `p_holm = 0.047`).
- **Reference mastering to an AI song (`matchering_suno`):** Producers increasingly use AI-generated demos as tonal mastering references. Even though the Suno v5.5 reference (`suno_v5_5_01_18df28a0.mp3`) itself carries a pronounced `200 Hz` decoder comb (`z_decoder = 13.3`), `Matchering 2.0`'s smoothed match-EQ curve **cannot copy narrow 1-bin deconvolution spikes** ([plot below](figures/stage_d_acestep_forensics.png), bottom panel): **`0 / 135` (`0.0%`)** mastered human mixes acquired a comb in `WhyFlagged`, `fourier_codec`, `cepstral_codec` or `lofcz`. `SpecTTTra alpha 120s` showed a small upward continuous logit shift (`+0.53` logits, Wilcoxon `p < 1e-17`) from broad tonal tilt, moving binary flags by `+2.2` points (`0.0% -> 2.2%`, `3 / 135`, 95% interval `-0.9` to `+6.3`, `p_holm = 0.75`), while `spec_g120`, `fourier_sonics` and `ast60` moved `-2.2` to `-3.0` points downward.
- **Aggressive multiband loudness mastering (`ott_loud`):** Three-band Linkwitz-Riley (`250 Hz`, `2,500 Hz`) upward + downward OTT compression (lifting quiet high-band detail by up to `+12 dB`), soft `tanh` saturation and `-8.0 LUFS` / `-0.3 dBFS` brickwall limiting (re-normalised to `-14 LUFS`) produced **no increase** on any detector (all pairwise 95% upper bounds `<= +4.1` points; `0.0%` decoder combs).

### Vocal pitch correction (`n = 49` 30 s singing excerpts, bare vocal & full mix)
- **Why hard Auto-Tune does not trigger `WhyFlagged` or `cepstral_codec`:** `0 ms` hard chromatic pitch correction (`autotune_hard`, `0%` vibrato) snaps voiced frames to exact 12-TET frequencies. On bare vocals, removing vibrato visibly increases harmonic comb regularity: `WhyFlagged`'s pitched/unidentified comb rate jumped from **`0.0%` (`0 / 49`)** on untouched and naturally tuned vocals (`melodyne_natural`, `70%` pull, `65%` vibrato kept) to **`32.7%` (`16 / 49`)** on `autotune_hard_vocal` (`median_z_other`: `4.48 -> 6.01`). Crucially:
  1. `WhyFlagged`'s dominance check (`SHARE`) rejected **16 of 16 (`100%`)** as musical notes (`unidentified`) rather than neural decoder grids (**`0.0%` false decoder attributions** across all vocal and mix conditions).
  2. Unlike Stage B's continuous held synth chord (`67%` flagged by `cepstral_codec`), a singer changes pitch across syllables, so no single harmonic spacing persists across the 30 s average (`cepstral_codec`: **`0.0%`** across every pitch-correction condition).
- **Score shifts on spectrogram transformers, first 49 songs:** No binary flag increase was statistically significant (`p_holm >= 0.25` across all tests), but TD-PSOLA phase-vocoder resynthesis nudged continuous logits upward on `SpecTTTra alpha 5s` (`4.1% -> 12.2%` on bare vocals, `+8.2` points, `p_holm = 0.50`; `0.0` point change in mixes) and `AST-60s` (`4.1% -> 10.2%` on `melodyne_natural_mix`; `4.1% -> 14.3%` [`2 / 49 -> 7 / 49`, `+10.2` points, raw McNemar `p = 0.063`, `p_holm = 0.25`] on `autotune_hard_mix`). With 49 excerpts, extreme `0 ms` hard Auto-Tune leaves up to `+21.9` points open on `AST-60s`.

#### Follow-up on more and longer songs (24 Dec 2026)

The hint on `AST-60s` was real. [src/check_autotune.py](src/check_autotune.py) fixed its pass rule before scoring. All rows are full mixes on `AST-60s`:

| Test | Songs | Tuning | Flagged before | Flagged after | Newly flagged / no longer flagged | p |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| New songs, 30 s looped to 60 s | 86 | hard | 9.3% | 16.3% | 6 / 0 | 0.031 |
| | 86 | natural | 9.3% | 12.8% | 3 / 0 | 0.75 (Holm) |
| All songs, 60 s without a loop | 135 | hard | 6.7% | **14.1%** | 10 / 0 | 0.002 |
| | 135 | natural | 6.7% | **11.9%** | 7 / 0 | 0.016 |
| Control: same tool, pitch unchanged | 135 | none | 6.7% | 6.7% | 0 / 0 | 1.0 |

- **It is the change of pitch.** Running the voice through Praat without moving any note changes no verdict. That leaves two possible reasons: the tuned notes themselves, or the small artefacts this method makes when it moves them.
- **The effect is modest:** 5 to 7 more songs in 100, with 95% intervals from +1.1 to +12.9 points.
- **Most of it comes from the 86 songs of the MUSDB training set.** In the 49 test songs hard tuning took 1 flag to 3, and natural tuning changed nothing.
- **On new songs the second hint did not repeat:** `SpecTTTra alpha 5s` on bare vocals went from 11.6% to 15.1% (4 / 1, Holm p = 0.75).
- **This is Praat's TD-PSOLA, not Antares Auto-Tune or Melodyne.** The commercial tools may do better or worse.

Tables: [stage_d_check_autotune.csv](results/stage_d_check_autotune.csv).

---

## 3. Do 2024 detectors still catch 2025–2026 AI music generators?

![Generational recall across 2024 and 2025-2026 AI music generators](figures/stage_d_generations.png)

### Four distinct failure and survival regimes

1. **Published `SpecTTTra` weights suffer severe generational collapse.**
   Trained on the 2024 SONICS dataset (`16 kHz`, `~35 kbps` mono MP3s of Suno v3/v3.5 and Udio), all four `SpecTTTra` variants drop from **`96-100%`** recall on 2024 SONICS to:
   - **`0% / 0% / 0% / 5%`** on **Suno v4.5 (`chirp-auk`, `n = 40`, 120 s)**
   - **`0% / 0% / 0% / 0%`** on **Suno v5 (`chirp-crow`, `n = 40`, 120 s)** (`0` of `160` evaluations!)
   - **`5-18%`** on **Suno v5.5 (`chirp-fenix`, `n = 40`, 120 s)**
   - **`12.5%`** (`120 s` models) and **`25-58%`** (`5 s` models) on modern `48 kHz` stereo **Udio (`n = 40`)**
   - **`10-37%`** on local uncompressed **`ACE-Step-v1-3.5B` `44.1 kHz` WAVs (`n = 30`, 30 s)**
   Skipping the `35 kbps` SONICS MP3 conversion (`_nomp3` in [stage_d_modern.csv](results/stage_d_modern.csv)) raises `SpecTTTra alpha 120s` slightly (to `7.5%` on Suno v4.5, `10%` on Suno v5, `32.5%` on Suno v5.5, `30%` on Udio, and `40%` on ACE-Step), so the MP3 step is not the reason.

   **Like-for-like check (24 Dec 2026).** The 2024 songs above are 16 kHz mono files and the new ones 48 kHz stereo, so the drop could still have come from the files. [src/check_suno.py](src/check_suno.py) therefore scores older Suno songs from the same source and in the same format as the v4.5 set. It is the generation: detection is nearly intact on v3.5, slips on v4 and is gone on v4.5.

   | Suno version, all as 48 kHz stereo MP3 | Songs | SpecTTTra (four models) | `lofcz` | `fourier_sonics` |
   | --- | ---: | ---: | ---: | ---: |
   | v3 | 7 | 86-100% | 100% | 100% |
   | v3.5 | 40 | 90-95% | 100% | 100% |
   | v4 | 33 | 42-85% | 97% | 100% |
   | v4.5 | 40 | 0-5% | 100% | 68% |
   | v5 | 40 | 0% | 100% | 65% |
   | v5.5 | 40 | 5-18% | 100% | 95% |

   120 s of each song. SpecTTTra and `fourier_sonics` after the SONICS MP3 step, `lofcz` at full quality. Table: [stage_d_check_suno.csv](results/stage_d_check_suno.csv).

2. **Empirical spectral classifiers (`lofcz`, `fourier_sonics`) generalise across commercial Suno/Udio updates, but fail completely on an unseen open foundation generator (`ACE-Step 3.5B`).**
   - `lofcz` (`1-8 kHz` spectral-peak logistic classifier) flags **`100%`** of Suno v4.5, v5 and v5.5 and **`98%`** of modern Udio at 120 s (`80-100%` at 30 s), **yet flags `0%` (`0 / 30`) of uncompressed `ACE-Step 3.5B` WAVs**.
   - `fourier_sonics` (`1-7 kHz`, fitted on 2024 SONICS) flags `68% / 65% / 95%` of Suno v4.5 / v5 / v5.5 at 120 s (`88% / 72% / 100%` without the 35 kbps MP3 step) and `98%` of modern Udio, **yet flags only `3-7%` (`1-2 / 30`) of `ACE-Step 3.5B` WAVs**.

3. **Physical transposed-convolution forensics (`WhyFlagged`, zero trained weights) catches `100%` of `ACE-Step 3.5B` and `92-100%` of `48 kHz` Suno v4.5–v5.5 zero-shot.**

![Physical 5-16 kHz spectral residual of ACE-Step 3.5B, Suno v5.5, and AI-referenced Matchering](figures/stage_d_acestep_forensics.png)

| Modern generator (`n`) | Native delivery format | Median cutoff (`WhyFlagged`) | Dominant `5-16 kHz` comb spacing | Frozen `WhyFlagged` decoder comb rate (`120 s` / `30 s`) |
| --- | --- | --- | --- | --- |
| **ACE-Step-v1-3.5B (`30`)** | Local `44.1 kHz` stereo PCM WAV | None (`0%` cliff — vocoder harmonics reach `22 kHz`) | **`86.13 Hz`** (`44,100 / 512`, `ADaMoSHiFiGANV1` strides `[4,4,2,2,2,2,2]`) | **`100.0%` / `100.0%`** (`upsampler_44k1`, median `z = 19.1`) |
| **Suno v4.5 `chirp-auk` (`40`)** | `48 kHz` stereo MP3 (`~186 kbps`) | `18.18 kHz` (`88%` MP3 cutoff) | **`200.0 Hz`** (`48,000 / 240`), caught via `400.0 Hz` teeth | **`97.5%` / `92.5%`** (`encodec_family`, median `z = 12.1`) |
| **Suno v5 `chirp-crow` (`40`)** | `48 kHz` stereo MP3 (`~192 kbps`) | `18.14 kHz` (`92%` MP3 cutoff) | **`200.0 Hz`** (`48,000 / 240`), caught via `400.0 Hz` teeth | **`100.0%` / `92.5%`** (`encodec_family`, median `z = 12.9`) |
| **Suno v5.5 `chirp-fenix` (`40`)** | `48 kHz` stereo MP3 (`~192 kbps`) | `18.10 kHz` (`88%` MP3 cutoff) | **`200.0 Hz`** (`48,000 / 240`), caught via `400.0 Hz` teeth | **`92.5%` / `95.0%`** (`encodec_family`, median `z = 13.3`) |
| **Udio modern (`40`)** | `48 kHz` stereo MP3 (`~256-320 kbps`) | `20.17 kHz` (`92%` MP3 cutoff) | **None** (`median z_decoder = 1.58`, indistinguishable from human mixes) | **`0.0%` / `0.0%`** |

Two physical insights stand out:
- **Why SONICS hid Suno's high-frequency decoder comb:** In the 2024 SONICS benchmark, all AI tracks were distributed as `16 kHz` mono MP3s (cutting off around `7.3 kHz`, completely removing the `5-16 kHz` passband where `WhyFlagged` looks). On native `48 kHz` stereo exports, Suno v4.5 (`chirp-auk`), v5 (`chirp-crow`) and v5.5 (`chirp-fenix`) all exhibit a razor-sharp **`200.0 Hz` (`48,000 / 240`, i.e. a `5 ms` latent frame hop)** deconvolution comb across `5-16 kHz`, which frozen Stage C `WhyFlagged` catches at **`92.5-100%`** via its `400.0 Hz` harmonic grid! (The remaining `5-7.5%` of Suno tracks have `200.0 Hz` fundamental energy strong enough to exceed `400.0 Hz` by more than `1 / 0.55`, so frozen `WhyFlagged` conservatively labels them `unidentified` near `200.0 Hz`.) **Since version 0.2.0 WhyFlagged names this comb:** it recognised 86 of 90 v4.5-v5.5 songs it had never seen, and none of 882 human files, 135 of them saved as 48 kHz MP3 ([validation](whyflagged/README.md#how-far-to-trust-the-comb-test)).
- **Why `ACE-Step 3.5B` has no `16 kHz` brickwall cutoff despite `f_max = 16,000 Hz`:** `ADaMoSHiFiGANV1` conditions on a `0-16 kHz` mel spectrogram, but its seven time-domain `SnakeBeta` + transposed-convolution upsampling stages generate nonlinear upper harmonics all the way to `22.05 kHz` (`cutoff = None` on `30 / 30` WAVs)—and in doing so stamp an unmistakable `44,100 / 512 = 86.13 Hz` stride comb onto **`30 / 30` (`100%`)** songs across all 10 genres (and identically onto ACE-Step's default `48 kHz` resampled WAV export: `z_decoder = 18.81` vs `18.81`).

---

## 4. Scoring your own Splice Variations (Question 2)

The set, the rules and the predictions are fixed in [STAGE_D_PROTOCOL.md](STAGE_D_PROTOCOL.md#splice-variations-rules-for-the-pairs).

[src/pairs.py](src/pairs.py) is upgraded and ready for user-supplied Splice `(original, variation)` pairs. Place matching files in the pre-created drop-in folders:

```text
data/splice/
  original/
    kick_loop_120.wav
    soul_vocal_chop.wav
  variation/
    kick_loop_120.wav              # exact filename, exact stem, or *_variation / *_var / *_ai suffix
    soul_vocal_chop_variation.wav
```

Then run:

```bash
.venv/bin/python src/pairs.py data/splice/original data/splice/variation
```

Both files of a pair are first cut to the length of the shorter one, from the start. For Splice, `src/collect_splice.py` fills the `variation` folder from the plugin's own files.

What it automatically runs and writes ([results/scores_pairs.csv](results/) and `results/summary_pairs.csv`):
1. **Solo sample evaluation:** Loops short one-shots/loops (`< 5 s`) cleanly without silence padding, normalises to `-14 LUFS`, and scores all **9 open study detectors** (`spec_a5_mean`, `spec_g5_mean`, `spec_a120`, `spec_g120`, `fourier_codec`, `fourier_sonics`, `cepstral_codec`, `lofcz`, `ast60`) plus **`WhyFlagged`** (`wf_decoder_comb`, `wf_comb_label`, `wf_comb_hz`, `wf_z_decoder`, `wf_cutoff_hz`).
2. **In-mix evaluation (`-6 LU`):** Places each original and each Variation inside the same 30 s human MUSDB backing track at `-6 LU` (`--mix-level-lu -6`, skippable via `--solo-only`), testing whether any detector trace survives inside a real human arrangement.
3. **Paired statistics:** Exact McNemar p-values (Holm-corrected across all detectors), paired Newcombe 95% intervals, and Wilcoxon logit-score shifts. About **30 pairs** suffice to detect a large decoder/classifier effect; **75+ pairs** are needed to rule out a `< +5` percentage-point effect.

---

## How the predictions did

| Prediction ([STAGE_D_PROTOCOL.md](STAGE_D_PROTOCOL.md)) | Outcome |
| --- | --- |
| 1. `matchering_human` and `ott_loud` stay below `< +5` points upper bound on gated detectors, with `0%` decoder combs in `WhyFlagged` | **Held completely.** Every pairwise 95% upper bound is `<= +4.1` points (`<= +3.5` for `matchering_human`), and `0 / 135` (`0%`) combs in `WhyFlagged` |
| 2. `matchering_suno` transfers `0%` decoder combs and `< +5` points on Fourier/`WhyFlagged`, while spectrogram transformers might shift slightly from broad tonal tilt | **Held completely.** `0%` combs (`[-2.8, +2.8]` points) and `-2.2` points on `fourier_sonics`; `spec_a120` shifted `+0.53` logits (`+2.2` points binary, `p_holm = 0.75`) |
| 3. Natural pitch tuning causes no increase; hard `0 ms` Auto-Tune may modestly raise `cepstral_codec` on bare vocals (diluted in mixes), while `WhyFlagged` keeps false decoder attributions near `0%` | **Wrong on natural tuning, partly right on the rest (updated 24 Dec 2026).** On 135 longer mixes both tunings raise flags on `AST-60s` (+5 and +7 points), a detector the prediction did not name. `0.0%` false decoder attributions in `WhyFlagged` (rejecting all `32.7%` musical note combs on bare hard Auto-Tune!), and `0.0%` on `cepstral_codec` too because syllable pitch changes break up the static comb.  |
| 4. Frozen `WhyFlagged` catches `ACE-Step 3.5B` WAVs via a `"44.1 kHz power-of-two upsampler"` (`86.13 Hz`) comb and/or `~16 kHz` shelf even if `SpecTTTra` misses many | **Held on the comb (`30 / 30 = 100%` at `86.13 Hz`, vs `10-37%` on `SpecTTTra` and `0%` on `lofcz`).** No `16 kHz` cliff exists because `ADaMoSHiFiGANV1`'s time-domain nonlinearities synthesize upper harmonics past `16 kHz` |
| 5. Suno-trained detectors (`SpecTTTra`, `fourier_sonics`, `lofcz`) lose substantial recall on Suno v5 and v5.5 vs 2024 v3/v3.5 | **Held dramatically for `SpecTTTra` (`96-100% -> 0%` on Suno v5 and `5-18%` on v5.5), partly for `fourier_sonics` (`100% -> 65%` on v5, `18%` at 30 s), and falsified for `lofcz` (`100%` across v4.5-v5.5, though `0%` on ACE-Step 3.5B)** — plus the unexpected bonus that frozen `WhyFlagged` catches `92.5-100%` of `48 kHz` Suno v4.5–v5.5! |

---

## Limits

- **Open DSP approximations for commercial studio plugins.** Because iZotope Ozone, Celemony Melodyne and Antares Auto-Tune plugins were not installed on this test machine, Stage D tested open, reproducible DSP equivalents (`Matchering 2.0`, 3-band Linkwitz-Riley `OTT + -8 LUFS` limiting, and `Praat TD-PSOLA` natural + `0 ms` hard chromatic pitch correction). If a commercial plugin introduces a *neural* resynthesis vocoder (for example an AI voice-timbre or neural harmonic-exciter module), it should be tested directly with `src/pairs.py` or `whyflagged compare`.
- **Sample size on vocal pitch correction.** The follow-up covers `AST-60s` in full mixes, and `SpecTTTra alpha 5s` on bare vocals. For the other detectors there are only the first 49 excerpts, which leave up to `+22` points open.
- **Commercial vs open detectors.** As in the rest of the study, no closed distributor detector (e.g. Deezer's internal production classifier) was tested.

---

## Reproduce

```bash
# 1. Generate 30 uncompressed 44.1 kHz ACE-Step-v1-3.5B WAVs across 10 genres (arm64 Python 3.11 venv)
PYTHONPATH=data/stage_d/third_party/ACE-Step .venv-acestep/bin/python src/render_acestep.py

# 2. Pull modern commercial generator tracks (Suno v4.5, v5, v5.5, Udio) & render pitch + mastering sets
.venv/bin/python src/stage_d_material.py pull_modern
.venv/bin/python src/stage_d_material.py pitch
.venv/bin/python src/stage_d_material.py master

# 3. Score all 9 open detectors + frozen WhyFlagged, build statistical tables, and draw figures
.venv/bin/python src/stage_d_score.py cpu  master pitch modern_gen modern_gen30
.venv/bin/python src/stage_d_score.py spec master pitch modern_gen modern_gen30
.venv/bin/python src/stage_d_score.py ast  master pitch modern_gen modern_gen30
.venv/bin/python src/analyse_stage_d.py
.venv/bin/python src/figures_stage_d.py

# 4. Follow-ups of 24 Dec 2026
.venv/bin/python src/check_suno.py pull      # then: old, human48, summary
.venv/bin/python src/check_autotune.py render new_songs && .venv/bin/python src/check_autotune.py score new_songs
.venv/bin/python src/check_autotune.py render longer && .venv/bin/python src/check_autotune.py score longer
.venv/bin/python src/check_autotune.py resynth && .venv/bin/python src/check_autotune.py summary
```
