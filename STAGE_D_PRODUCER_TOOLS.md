# Stage D: automated mastering, vocal pitch correction, modern generators (2025–2026), and Splice pairs

Stage D closes the remaining producer-tool and generator-generalisation gaps identified after [Stage B](STAGE_B_TOOLCHAIN.md) and [Stage C (`WhyFlagged`)](whyflagged/README.md).
The questions, sample sizes, loudness rules, nine open detectors, frozen `WhyFlagged` engine and five falsifiable predictions were fixed in [STAGE_D_PROTOCOL.md](STAGE_D_PROTOCOL.md) (commit `3ab7e6d`) before any Stage D audio was downloaded, rendered or scored.

## Answers

| Question | Tested material | Result across 9 open detectors | `WhyFlagged` physical trace |
| --- | --- | --- | --- |
| **1. Automated mastering (`master`)** | 135 full-length (`>=140 s`) human MUSDB mixes mastered via `Matchering 2.0` (to either a human FMA reference or a **Suno v5.5 AI reference**) or aggressive 3-band `OTT + -8 LUFS` loudness limiting | **No significant increase on any detector** (`0 / 27` tests significant after Holm correction). Human-ref `Matchering` and `OTT + -8 LUFS` stay below **+4.1 points** (95% upper bound) on every detector. Suno-ref `Matchering` nudges `SpecTTTra alpha 120s` logits slightly (`+0.53`), adding `+2.2` points (`0% -> 2.2%`, `p_holm = 0.75`) | **0% decoder combs** (`0 / 135` in all three conditions — FIR match-EQ does **not** copy Suno's comb teeth onto human mixes) |
| **2. Vocal pitch correction (`pitch`)** | 49 MUSDB 30 s singing excerpts tuned with `Praat TD-PSOLA` at transparent Melodyne-style settings (`70%` pull, `65%` vibrato kept) and `0 ms` hard chromatic Auto-Tune (`0%` vibrato), bare vocal and full mix | **Yes, on one of nine detectors (corrected 24 Dec 2026).** The first 49 songs only hinted at it (2 flagged before, 7 after hard Auto-Tune in a mix, Holm p = 0.25). A follow-up on 135 songs with 60 s each confirms it for `AST-60s`: 6.7% flagged before, **14.1%** after hard Auto-Tune (p = 0.002) and **11.9%** after natural tuning (p = 0.016). The other eight detectors showed no significant increase in the first 49 songs. [Details](#follow-up-on-more-and-longer-songs-24-dec-2026) | **0% false decoder combs** (`0 / 49` in every condition; hard Auto-Tune raises pitched note combs to `33%` on bare vocals, and `WhyFlagged`'s dominance rule rejects **100%** as musical notes) |
| **3. Modern AI generators (`modern_gen`)** | 190 tracks: **Suno v4.5 (`chirp-auk`, 40)**, **Suno v5 (`chirp-crow`, 40)**, **Suno v5.5 (`chirp-fenix`, 40)**, stereo **Udio v1 (`40`, tagged 2024 — see correction below)**, and local uncompressed **ACE-Step 3.5B WAVs (30)** across 10 genres | **`SpecTTTra` collapses** from `96-100%` on 2024 SONICS to **`0-5%`** on Suno v4.5, **`0%`** on Suno v5, **`5-18%`** on Suno v5.5, **`12-58%`** on stereo Udio v1, and **`10-37%`** on ACE-Step 3.5B. `lofcz` and `fourier_sonics` still catch commercial Suno/Udio (`65-100%` at 120 s) **but drop to `0%` and `3-7%` on ACE-Step 3.5B** | **Catches `100%` (`30 / 30`) of local ACE-Step 3.5B WAVs** (`86.13 Hz` HiFi-GAN grid) **and `92-100%` of 48 kHz Suno v4.5, v5 and v5.5** (`200 / 400 Hz` codec grid), with **zero retraining** (`0%` on Udio when summed to mono; **correction 28 Dec 2026:** `97.5%` carry a `46.875 Hz` comb in the stereo side channel `L - R`, replicated on `95%` of independent `Udio v1.5` tracks) |
| **4. Splice Variations (`src/pairs.py`)** | 86 Splice loops (25 guitar, 20 keys, 21 drums, 20 vocals), each with its first Variation, cut to equal length, alone and `-6 LU` in a 30 s human mix | **No significant increase on any detector.** One is a hint: `SpecTTTra alpha 5s` flagged 12% of the originals and 24% of the Variations alone (raw p = 0.035, Holm p = 0.35). In a mix almost nothing changed | **None: `0 / 86`.** The Variations share a weak pattern of their own, but it is not a regular comb |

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
| **Udio (`40`, tagged `Udio v1`, 2024)** | `48 kHz` stereo MP3 (`320 kbps`) | `20.17 kHz` (`92%` MP3 cutoff) | **Mono sum: none** (`median z = 3.31`). **Stereo side (`L - R`): `46.875 Hz`** (`48,000 / 1024`, `median z = 12.47`, `39 / 40`) | **`0.0%` / `0.0%` (mono Stage C)**; **see correction below** |

> **Correction, 28 Dec 2026 (Udio version & stereo side-channel comb):** Two facts about the `udio_modern` set above were caught during the [28 Dec audit](AUDIT_2026_12_28.md):
> 1. **Version:** `ffprobe` tags show all 40 files from `blanchon/udio_dataset` are **`Udio v1` (`year=2024`, `320 kbps`)**, not 2025–2026 Udio v1.5/v2.
> 2. **Stereo comb:** Udio is **not** a comb-free decoder. Summing stereo to mono `(L + R) / 2` cancels a strong **`46.875 Hz` (`48,000 / 1024`)** comb present in the stereo side channel (`L - R`): `39 / 40` (`97.5%`, median `z = 12.47`, vs `0 / 40` in `L + R`). Streaming independent tracks from `ai-music/ai-music-deduplicated` replicated the same `46.875 Hz` side-channel comb on **`10 / 10` `Udio v1`** and **`19 / 20` (`95%`) `Udio v1.5`** tracks (`0 / 20` in `L + R`), versus **`0 / 49`** human stereo controls (`FMA` stereo MP3s, `MUSDB` stereo WAVs, and 48 kHz WAV / 256k–320k MP3 / 256k AAC / AAC→MP3 encodes). `WhyFlagged` 0.3.1+ now checks the stereo side channel and the `48 kHz` power-of-two grid.

Two physical insights stand out:
- **Why SONICS hid Suno's high-frequency decoder comb:** In the 2024 SONICS benchmark, all AI tracks were distributed as `16 kHz` mono MP3s (cutting off around `7.3 kHz`, completely removing the `5-16 kHz` passband where `WhyFlagged` looks). On native `48 kHz` stereo exports, Suno v4.5 (`chirp-auk`), v5 (`chirp-crow`) and v5.5 (`chirp-fenix`) all exhibit a razor-sharp **`200.0 Hz` (`48,000 / 240`, i.e. a `5 ms` latent frame hop)** deconvolution comb across `5-16 kHz`, which frozen Stage C `WhyFlagged` catches at **`92.5-100%`** via its `400.0 Hz` harmonic grid! (The remaining `5-7.5%` of Suno tracks have `200.0 Hz` fundamental energy strong enough to exceed `400.0 Hz` by more than `1 / 0.55`, so frozen `WhyFlagged` conservatively labels them `unidentified` near `200.0 Hz`.) **Since version 0.2.0 WhyFlagged names this comb:** it recognised 86 of 90 v4.5-v5.5 songs it had never seen, and none of 882 human files, 135 of them saved as 48 kHz MP3 ([validation](whyflagged/README.md#how-far-to-trust-the-comb-test)).
- **Why `ACE-Step 3.5B` has no `16 kHz` brickwall cutoff despite `f_max = 16,000 Hz`:** `ADaMoSHiFiGANV1` conditions on a `0-16 kHz` mel spectrogram, but its seven time-domain `SnakeBeta` + transposed-convolution upsampling stages generate nonlinear upper harmonics all the way to `22.05 kHz` (`cutoff = None` on `30 / 30` WAVs)—and in doing so stamp an unmistakable `44,100 / 512 = 86.13 Hz` stride comb onto **`30 / 30` (`100%`)** songs across all 10 genres (and identically onto ACE-Step's default `48 kHz` resampled WAV export: `z_decoder = 18.81` vs `18.81`).

---

## 4. Splice Variations (Question 2)

Splice's plugin makes AI variations of a loop. Are they flagged more often than the loops they came from?

**No detector flagged them significantly more.** 86 pairs, scored once, with the set, rules and predictions fixed beforehand in [STAGE_D_PROTOCOL.md](STAGE_D_PROTOCOL.md#splice-variations-rules-for-the-pairs).

![Share of original loops and Splice Variations flagged by each detector](figures/splice_flags.png)

| Loop on its own | Original | Variation | New / lost flags | Change, points (95% interval) | p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SpecTTTra alpha 5 s | 11.6% | 24.4% | 17 / 6 | +12.8 (+1.8 to +23.7) | 0.035 | 0.35 |
| SpecTTTra gamma 120 s | 5.8% | 14.0% | 9 / 2 | +8.1 (+0.2 to +16.8) | 0.065 | 0.59 |
| SpecTTTra gamma 5 s | 5.8% | 10.5% | 7 / 3 | +4.7 (-3.3 to +13.0) | 0.34 | 1.0 |
| SpecTTTra alpha 120 s | 19.8% | 17.4% | 4 / 6 | -2.3 (-10.2 to +5.5) | 0.75 | 1.0 |
| The other five detectors | 0-1% | 0-1% | at most 1 | at most +1.2 (up to +6.3) | 1.0 | 1.0 |

- **In a mix, 6 LU below the other instruments, almost nothing changed:** 0-3.5% flagged before and 0-2.3% after, depending on the detector.
- **An increase below 5 points is ruled out only for some:** both Fourier detectors and `lofcz` on single loops; `fourier_codec`, `lofcz`, `cepstral_codec` and both 120 s SpecTTTra models in a mix. For the rest it stays open, up to +8.1 points in a mix.
- **SpecTTTra also flags the originals:** 6-20% of untouched loops, depending on the model. A single loop is a poor thing to give it.

### Is the SpecTTTra rise real? Possibly

Everything in this part was added after the result was seen.

- **For:** the scores of both 5 s models moved up as a whole (Holm p = 0.001 and 0.02 over the ten measures), not only near the threshold. Two stretches of the same human loop hardly ever disagree (1 change in 67 loops on `alpha 5s`), so the detector is not simply jumpy.
- **Against:** the planned test misses significance after correction, and the two 120 s models point in opposite directions.
- **The planned repeat does not settle it.** Leaving out the 26 pairs whose original was flagged gives 0% to 18.3% on `alpha 5s` (Holm p = 0.01). That test is biased, and the bias was in my plan: with every flagged original removed, a change can only be an increase. Turned round, leaving out pairs whose *Variation* was flagged gives 8.0% to 0%.

A new set of about 170 pairs, with this one test planned, would have a 9 in 10 chance of confirming an effect of this size.

### A trace, but not a comb

WhyFlagged named a decoder in none of the 86 Variations. I had predicted at least 30%.

![Average fine spectrum of the originals and of the Variations](figures/splice_pattern.png)

There is a shared pattern all the same. Averaged over all 86, the Variations have weak extra lines at the same frequencies, and the originals do not. Lines picked on one half of the Variations measured 0.25 dB in the other half and 0.00 dB in the originals. They are unevenly spaced, so a test for regular combs cannot see them, and they are far too weak to point to in a single file.

I have not tried to build a detector from this pattern, because Splice's terms forbid using its sounds as training material for AI models.

### By instrument (described, not tested)

`SpecTTTra alpha 5s`, loop on its own, original to Variation: keys 5% to 35%, guitar 20% to 32%, vocals 15% to 20%, drums 5% to 10%. The groups are too small to compare. All detectors: [splice_groups.csv](results/splice_groups.csv).

### Scoring your own pairs

Put files with matching names in two folders, then:

```bash
.venv/bin/python src/pairs.py path/to/before path/to/after --out-prefix my_test
```

It cuts both files of a pair to the shorter length, scores all nine detectors and WhyFlagged, alone and `-6 LU` in a human mix, and writes `results/scores_my_test.csv` and `results/summary_my_test.csv`. About 30 pairs show a large effect. Ruling out a 5-point increase takes at least 75, and almost no false flags on the originals.

---

## How the predictions did

| Prediction ([STAGE_D_PROTOCOL.md](STAGE_D_PROTOCOL.md)) | Outcome |
| --- | --- |
| 1. `matchering_human` and `ott_loud` stay below `< +5` points upper bound on gated detectors, with `0%` decoder combs in `WhyFlagged` | **Held completely.** Every pairwise 95% upper bound is `<= +4.1` points (`<= +3.5` for `matchering_human`), and `0 / 135` (`0%`) combs in `WhyFlagged` |
| 2. `matchering_suno` transfers `0%` decoder combs and `< +5` points on Fourier/`WhyFlagged`, while spectrogram transformers might shift slightly from broad tonal tilt | **Held completely.** `0%` combs (`[-2.8, +2.8]` points) and `-2.2` points on `fourier_sonics`; `spec_a120` shifted `+0.53` logits (`+2.2` points binary, `p_holm = 0.75`) |
| 3. Natural pitch tuning causes no increase; hard `0 ms` Auto-Tune may modestly raise `cepstral_codec` on bare vocals (diluted in mixes), while `WhyFlagged` keeps false decoder attributions near `0%` | **Wrong on natural tuning, partly right on the rest (updated 24 Dec 2026).** On 135 longer mixes both tunings raise flags on `AST-60s` (+5 and +7 points), a detector the prediction did not name. `0.0%` false decoder attributions in `WhyFlagged` (rejecting all `32.7%` musical note combs on bare hard Auto-Tune!), and `0.0%` on `cepstral_codec` too because syllable pitch changes break up the static comb.  |
| 4. Frozen `WhyFlagged` catches `ACE-Step 3.5B` WAVs via a `"44.1 kHz power-of-two upsampler"` (`86.13 Hz`) comb and/or `~16 kHz` shelf even if `SpecTTTra` misses many | **Held on the comb (`30 / 30 = 100%` at `86.13 Hz`, vs `10-37%` on `SpecTTTra` and `0%` on `lofcz`).** No `16 kHz` cliff exists because `ADaMoSHiFiGANV1`'s time-domain nonlinearities synthesize upper harmonics past `16 kHz` |
| 5. Suno-trained detectors (`SpecTTTra`, `fourier_sonics`, `lofcz`) lose substantial recall on Suno v5 and v5.5 vs 2024 v3/v3.5 | **Held dramatically for `SpecTTTra` (`96-100% -> 0%` on Suno v5 and `5-18%` on v5.5), partly for `fourier_sonics` (`100% -> 65%` on v5, `18%` at 30 s), and falsified for `lofcz` (`100%` across v4.5-v5.5, though `0%` on ACE-Step 3.5B)** — plus the unexpected bonus that frozen `WhyFlagged` catches `92.5-100%` of `48 kHz` Suno v4.5–v5.5! |
| Splice 1. WhyFlagged finds a decoder comb in at least 30% of solo Variations and at most 5% of originals | **Wrong.** None of the 86 Variations, and none of the originals |
| Splice 2. SpecTTTra shows no significant increase on solo loops | **Held on the planned test**, with a hint of an increase on `alpha 5s` |
| Splice 3. No significant increase in a mix | **Held** |

---

## Limits

- **Open DSP approximations for commercial studio plugins.** Because iZotope Ozone, Celemony Melodyne and Antares Auto-Tune plugins were not installed on this test machine, Stage D tested open, reproducible DSP equivalents (`Matchering 2.0`, 3-band Linkwitz-Riley `OTT + -8 LUFS` limiting, and `Praat TD-PSOLA` natural + `0 ms` hard chromatic pitch correction). If a commercial plugin introduces a *neural* resynthesis vocoder (for example an AI voice-timbre or neural harmonic-exciter module), it should be tested directly with `src/pairs.py` or `whyflagged compare`.
- **Sample size on vocal pitch correction.** The follow-up covers `AST-60s` in full mixes, and `SpecTTTra alpha 5s` on bare vocals. For the other detectors there are only the first 49 excerpts, which leave up to `+22` points open.
- **Splice Variations.** One Variation each, default settings, plugin of December 2026. Some loops share a pack, and 37 of the 49 backing songs were used twice, so the pairs are not fully independent. Splice does not say how the originals were made. `SO_SH_96...python`, whose full 20 s carry a 200 Hz comb, shows nothing unusual in the 10 s used here.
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

# 5. Splice Variations (needs your own Splice files)
.venv/bin/python src/collect_splice.py
.venv/bin/python src/pairs.py data/splice/original data/splice/variation --out-prefix splice
.venv/bin/python src/analyse_splice.py
.venv/bin/python src/check_splice.py sections    # then: average, summary
.venv/bin/python src/figures_splice.py
```
