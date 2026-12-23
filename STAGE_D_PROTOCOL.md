# Stage D protocol: mastering, pitch correction, modern generators, and Splice pairs

Written 23 Dec 2026, before any Stage D audio was downloaded, rendered or scored. Any later change will be dated at the bottom with its reason.

## Questions

1. **Automated mastering (`master`):** Does passing a human mix through automated reference-matching mastering (`Matchering 2.0`, using either a human song or an AI song as the tonal reference) or aggressive multiband loudness mastering (`OTT` + `-8 LUFS` brickwall limiting) get it flagged more often than the untouched human mix?
2. **Vocal pitch correction (`pitch`):** Does non-neural pitch correction (`Praat TD-PSOLA`, tested at both transparent Melodyne-style tuning and `0 ms` hard chromatic Auto-Tune) get human singing flagged more often, alone or in a full mix?
3. **Newer AI generators (`modern_gen`):** Do the nine open detectors and `WhyFlagged`—most of them built around 2024 Suno v3/v3.5, Udio, or EnCodec—still catch **Suno v4.5 (`chirp-auk`)**, **Suno v5 (`chirp-crow`)**, **Suno v5.5 (`chirp-fenix`)**, full-bitrate **Udio**, and uncompressed local **ACE-Step 3.5B** WAVs?
4. **Paired samples / Splice Variations (`pairs.py`):** Ready-to-run 9-detector + `WhyFlagged` solo and `-6 LU` in-mix pipeline for user-supplied `(original, variation)` sample folders.

## Material

Loudness and peak rules match the rest of the study (`-14 LUFS`, `-1.0 dBFS` linear peak cap before scoring, so mastering loudness itself cannot act as a level confound).

| Set | Items | Control | Tested |
| --- | --- | --- | --- |
| `master` | 135 full-length (`>=140 s`) MUSDB songs, 120 s | `untouched` human mix | (a) `matchering_human`: Matchering 2.0 matched to a fixed held-out human FMA reference; (b) `matchering_suno`: Matchering 2.0 matched to a fixed Suno v5.5 reference (tests whether 4096-tap FIR match-EQ transfers AI spectral cues onto human music); (c) `ott_loud`: 3-band upward/downward OTT-style compression + soft saturation + `-8 LUFS` brickwall limiting, re-normalised to `-14 LUFS` |
| `pitch` | 49 MUSDB test songs, the 30 s with most singing (`data/stage_b/voice`) | `true_vocal` and `true_mix` | (a) `melodyne_natural`: TD-PSOLA pulling note medians 70% toward 12-TET while keeping 65% of vibrato/glides; (b) `autotune_hard`: TD-PSOLA `0 ms` hard chromatic snap (`0%` vibrato), each tested as bare vocal and in the full mix |
| `modern_gen` | 190 tracks across 5 modern generators | SONICS 2024 AI controls (`chirp-v3`, `chirp-v3.5`, `udio-120s`) and held-out human controls (`human_fma`, `human_musdb`) | `suno_v4_5` (`chirp-auk`, n = 40), `suno_v5` (`chirp-crow`, n = 40), `suno_v5_5` (`chirp-fenix`, n = 40), `udio_modern` (`blanchon/udio_dataset` high-bitrate stereo, n = 40), and `acestep_wav` (`ACE-Step-v1-3.5B` uncompressed 44.1 kHz WAVs generated locally across 10 genres, n = 30) |

## Detectors

The same nine detectors and quality gates (at least 80% of AI controls and at most 10% of human controls at threshold 0.5, separately at 120 s and 30 s) as [STAGE_B_PROTOCOL.md](STAGE_B_PROTOCOL.md), plus `WhyFlagged` (`whyflagged/diagnostics.py`, finalised in Stage C with no changes):

- `spec_a120`, `spec_g120`, `spec_a5_mean`, `spec_g5_mean` (16 kHz SONICS MP3 format, plus full-quality `_nomp3` check on `modern_gen` so high-bitrate Suno v5 / ACE-Step tracks are tested both ways).
- `fourier_codec` (5-16 kHz), `fourier_sonics` (1-7 kHz), `cepstral_codec` (shift-invariant 5-16 kHz).
- `lofcz` (`lofcz/ai-music-detector`, 1-8 kHz) and `ast60` (`AI-Music-Detection/ai_music_detection_large_60s`).
- `whyflagged` decoder-comb attribution (`encodec_family` or `upsampler_44k1`) and encoder cutoff check.

## Predictions (fixed before rendering or scoring)

1. **Automated mastering (`matchering_human` and `ott_loud`):** No meaningful increase (< +5 points upper bound across the 135 songs) on detectors that pass the gate, and 0% decoder combs in `WhyFlagged`. Neither FIR match-EQ nor multiband upward compression / brickwall limiting creates periodic deconvolution spikes.
2. **Mastering against an AI reference (`matchering_suno`):** Still no decoder comb (Matchering's smoothed FIR EQ curve cannot copy narrow 1-bin deconvolution spikes), and < +5 points on Fourier/WhyFlagged; learned spectrogram transformers (`SpecTTTra` / `ast60`) might shift slightly if they read broad spectral tilt, tested here.
3. **Vocal pitch correction (`melodyne_natural` and `autotune_hard`):** Natural tuning causes no significant increase. Hard `0 ms` Auto-Tune flattens vocal vibrato into fixed semitone frequencies—a milder, syllable-broken version of Stage B's held-chord effect—so `cepstral_codec` may show a modest false-flag increase on bare `autotune_hard` vocals, diluted away in full mixes, while `WhyFlagged`'s dominance rule (`SHARE`) should keep false decoder attributions near 0%.
4. **ACE-Step 3.5B (`acestep_wav`):** Inspection of `ACE-Step/ACE-Step-v1-3.5B/music_vocoder/config.json` shows `ADaMoSHiFiGANV1` at `44,100 Hz` with 7 transposed-convolution upsamplers (`[4, 4, 2, 2, 2, 2, 2]`, stride product `512` -> `86.13 Hz` grid) and `f_max = 16,000 Hz`. Prediction: **`WhyFlagged` (with zero retraining) will detect a `"44.1 kHz power-of-two upsampler"` comb and/or `~16 kHz` vocoder shelf on a majority of uncompressed `ACE-Step` WAVs**, even if 2024 Suno-trained spectrogram classifiers (`SpecTTTra`) miss many of them!
5. **Suno v4.5 / v5 / v5.5 vs 2024 Suno v3/v3.5:** Detectors trained only on 2024 Suno v3/v3.5 (`SpecTTTra`, `fourier_sonics`, `lofcz`) will lose substantial recall on Suno v5 (`chirp-crow`) and v5.5 (`chirp-fenix`) compared with their 99-100% recall on SONICS v3/v3.5, quantifying generational detector decay.

## Analysis

- Paired human sets (`master`, n = 135; `pitch`, n = 49): exact McNemar (Holm-corrected across conditions within each set and detector), Newcombe 95% intervals (pairwise and Bonferroni family-wise), and Wilcoxon logit-score shifts, identical to `analyse_stage_b.py`.
- `modern_gen` (unpaired positive sets, n = 30-40 per generator): flag rate (recall) at threshold 0.5 with Wilson 95% intervals across all 9 detectors + `WhyFlagged` comb/cutoff rates, compared side-by-side against SONICS `chirp-v3`, `chirp-v3.5` and `udio-120s`.

## Later changes

Logged 23 Dec 2026, all made before the affected material was scored:

- **ACE-Step render settings.** Final renders use 27 Euler steps (ACE-Step's fast preset, not 40), 31 s duration (so a full 30 s is available unpadded), the transformer in bfloat16 and the DCAE/vocoder in float32, and `decode_overlap` (the plain decoder ran out of unified memory on the 16 GB M2). Track 01 was re-rendered under these settings. A 48 kHz export of track 01 was only used to check that resampling does not change the WhyFlagged verdict.
- **ACE-Step track count.** `acestep_wav` is 30 tracks scored at 30 s, and its 120 s rows repeat the same audio looped. Treat its 30 s row as the primary result.
- **Gate row for WhyFlagged.** WhyFlagged is not a Suno classifier, so its gate row only requires <= 10% human false flags.
- **Extra scoring outputs.** `_nomp3` SpecTTTra / Fourier / lofcz variants were added for `modern_gen`; these were in the protocol text but not in the table.
- **Suno comb wording.** Suno v4.5-v5.5 combs were attributed by frozen WhyFlagged to the `encodec_family` label via 400 Hz teeth (dominant spacing 200 Hz). The label names the EnCodec family grid; it is not proof of an EnCodec decoder.
