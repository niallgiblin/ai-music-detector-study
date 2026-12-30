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

Logged 24 Dec 2026:

- **Two follow-ups, added after the results were seen.** `src/check_autotune.py` repeats the hard Auto-Tune hint on new songs and on longer audio. `src/check_suno.py` compares old and new Suno versions in one file format. Their pass rules are written in the scripts and were fixed before scoring.
- **WhyFlagged 0.2.0** names Suno's 200 Hz comb (`suno_family`). The Stage D numbers come from the version before it, which called most of these combs `encodec_family`.

## Splice Variations: rules for the pairs

Fixed 24 Dec 2026, before any Variation was made or scored. Changed on 28 Dec 2026, before any pair was scored: see [the changes](#changes-on-28-dec-2026).

**Already seen:** 24 guitar originals, measured alone with WhyFlagged and four of the nine detectors (`fourier_codec`, `fourier_sonics`, `cepstral_codec`, `lofcz`). One stood out: `SO_SH_96_guitar_acoustic_rhythm_python_Gmin` is flagged by `lofcz` (0.52) and has a comb at 200 Hz, like Suno songs. The cause is unknown.

**The set:** 86 pairs, one Variation each (80 in the first version).

| Guitar | Piano or keys | Drums | Vocals |
| --- | --- | --- | --- |
| 25 | 20 | 21 | 20 |

- At least 8 s long. No short one-shots, pads or chords held throughout, or bass-only loops.
- One loop per pack where possible, from packs released before 2023 where the date is known. (The guitar loops already here include a few from the same pack.)

**Making a Variation**
- Project tempo and plugin key match the original. No key is set for drums. Every other setting (scale, pitch weights, adherence, complexity) stays at its default.
- A loop with no tempo in its name uses the tempo Splice shows, or 120 BPM if it shows none.
- Always the first of the five. Never chosen by ear or by score.
- The file comes from the plugin's own folder, not from a DAW export, which could stretch it. `src/collect_splice.py` copies it from there under the original's name.
- The plugin can save two copies. The one without a tempo in its name is used, because the other is matched to the project tempo.
- If a loop has more than one set, the first set counts, unless it was made with wrong settings. That is logged here.
- The first four pairs, one per type, are checked for format, length, key and tempo before the rest are made. They stay in the set unless the settings have to change.

**Leaving pairs out:** only for technical reasons (exact duplicate, unreadable file, a loop the plugin refuses), never because of a score. Each case is logged here.

**Analysis**
- Each original is cut to the length of its Variation, from the start, before anything is scored. `src/pairs.py` does this for every pair.
- Main result: `src/pairs.py`, solo and at -6 LU in a mix, share flagged at 0.5, exact McNemar with Holm correction within each context, Newcombe 95% interval. "No meaningful increase" needs an upper bound below +5 points.
- Repeated without the pairs whose *original* is flagged by any detector or has a decoder comb, because we cannot be sure those originals are untouched recordings.
- Instruments are described, not tested: the groups are too small.

**Predictions**
1. WhyFlagged reports a decoder comb in at least 30% of the solo Variations and in at most 5% of the originals. Splice's researchers describe a diffusion model working on a compressed version of the sound, which needs a neural decoder at the end.
2. SpecTTTra shows no significant increase on solo loops. It hardly reacted to neural codecs or stem separation either.
3. At -6 LU in a mix, no detector shows a significant increase.

**Licence:** Splice's terms forbid using its sounds as "source or training material" for AI models. So the pairs are only scored. No detector is fitted on them, unlike in Stage B. The audio stays in `data/`, which is not in git, and Splice should be asked before results are published.

### Changes on 28 Dec 2026

Made after all the originals were downloaded and a first Variation had been created in the plugin, but before any pair was scored. None of the 62 new originals has been scored either.

- **86 pairs instead of 80.** One more drum loop and five more vocals were downloaded than planned, and all are kept. If plugin credits run short, the set goes back to 80 by dropping one drum loop and five vocals, chosen before they are scored.
- **Exact duplicate removed:** a second copy of `TRKTRN_HGLKBN_158_Electric_Guitar_Loop_Shackles_Stack_Dry_Db`.
- **Three vocals labelled as one-shots are kept:** `FNF_ME_vox_choir_hymm_male_female_choir_church` and the two `VOX_SIRMA_vocal_oneshot_adlib_cinematic` files. The rule was meant for short sounds. These last 21 to 27 s and are sung phrases.
- **One spoken-word file is kept as a vocal:** `OS_MB_SFX_Childsplay_Intro_Vocal`. The detectors were built for songs, so its scores say less.
- **Two pads are kept:** `Bpm095_D_SpaceOrgan` and `Bpm122_G_MuffledOrgan_Synth`. They are played phrases. The longest stretch on the same notes is about 6 s and 4 s, while the held chord in Stage B lasted the whole song.
- **Several packs give more than one loop.** They are not replaced, because the rule only asked for one per pack where possible.
- **Five loops have no tempo in their name:** the choir file, the two SIRMA files, the spoken-word file and `SC_ET_guitar_electric_drone_brush_distorted_full_Dmin`. In the other 81 the tempo fits the length.

Added later the same day, after 23 Variations (20 vocals, one drum loop, one guitar, one piano) had been made. Their length, tempo and notes had been checked, but no detector had been run on them.

- **The first four passed the check.** They were first exported from REAPER. The plugin's own copies replace those exports in the analysis; the two differ very little, mostly above 20 kHz.
- **Equal-length rule.** All 23 Variations last 8 to 16 s, and 21 are shorter than their original. Wherever the file name gives a tempo, they last exactly 4 or 8 bars of four beats. Length alone changes detection: on 60 guitar clips sent through a neural codec, WhyFlagged found the trace in 37% at 4 s, 67% at 8 s and 78% at 16 s. Without this rule the longer originals would not be a fair comparison.

**All 86 pairs complete, 28 Dec 2026, logged before scoring:**

- **Nothing is left out.** No Variation is silent, damaged or the same recording as its original. All last 8 to 16 s. Wherever the file name gives a tempo, they last exactly 2, 4 or 8 bars of four beats.
- **Two loops have a second set:** `SC_SP_105_piano_strange_afternoon_flutter_Cmaj` and `GIO_FET_80_guitar_acoustic_riff_bulerias_fine_12_8_time_A`. The first set is used, as the rule says.
- **One Variation is not used,** because its original is not in the study: `SOUNDDOCTRINE_beloved_melodic_loop_7_soulful_clean_guitar_lead_60_bpm_F#min`.
- **The repeat analysis** leaves out a pair when its original, scored alone, is flagged at 0.5 by any of the nine detectors or gets a decoder label from WhyFlagged.

**Logged 28 Dec 2026, after the result:**

- **The repeat analysis planned above is biased.** Leaving out every pair whose original is flagged sets the originals to 0%, so a change can only be an increase. It is reported, but no conclusion rests on it.
- **Two checks were added** in `src/check_splice.py`: two stretches of the same human loop against each other, and the average fine spectrum of all Variations. Both are exploratory. The second is descriptive: no detector was fitted on Splice audio.

**Logged 30 Dec 2026:** the results will be published without asking Splice first. The user decided this, because it is an educational project. The audio stays out of git, as before.
