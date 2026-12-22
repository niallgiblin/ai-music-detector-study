# Protocol

Written 21 Dec 2026, before any test condition was scored. Later changes are listed at the bottom with their reason.

## Questions

1. Does human guitar through a neural amp capture get flagged more often than the same take through a conventional amp sim?
2. Do Splice Variations get flagged more often than their original samples?
3. Does an otherwise human mix containing such a guitar get flagged as a whole?

## Prediction for question 1

The Fourier account (Afchar et al. 2025) ties the spectral peaks to upsampling by transposed convolution in a decoder.
NAM's A2 config is a stack of dilated convolutions at audio rate, and its source contains no upsampling layer.
So the Fourier detectors should **not** react to NAM. The learned detectors (SpecTTTra) have no such guarantee.

## Conditions (all built from the same 240 EGDB DI clips)

| Condition | Chain | Role |
| --- | --- | --- |
| `di` | dry DI | reference |
| `conv_{clean,crunch,high}` | Emissary (circuit-modelled, not neural) + cab IR | control |
| `nam_{clean,crunch,high}` | NAM A2 capture **of that same Emissary setting** + same cab IR | primary test |
| `rig_{clean,crunch,high}` | real-world A2 captures: Twin Reverb, Hiwatt DR103, Orange TH30 (cab included) | secondary test |
| `codec_encodec` | `conv_crunch` passed through a neural codec (EnCodec 48 kHz, 24 kbps) | sensitivity check |

- **Why matched captures:** a Hiwatt capture differs from Emissary in tone as well as in being neural. A capture of the same setting differs only in being neural.
- **Why the codec condition:** if NAM is not flagged, that only means something if the detector *can* flag solo guitar that went through a neural decoder.

Final audio: 44.1 kHz mono, -14 LUFS, no clipping. All chains run at 48 kHz, so resampling is the same for every condition.

## Detectors

| Name | What | Input |
| --- | --- | --- |
| `spec_a120`, `spec_g120` | SONICS SpecTTTra alpha / gamma, 120 s, published weights | 16 kHz |
| `spec_a5`, `spec_g5` | same, 5 s | 16 kHz |
| `fourier_codec` | re-implemented Fourier fingerprint + logistic regression, 5-16 kHz; fitted on FMA vs the same FMA tracks through EnCodec | 44.1 kHz |
| `fourier_sonics` | same method, 1-8 kHz; fitted on FMA vs SONICS train songs | 16 kHz |

Deezer published code but no weights, so the two Fourier detectors have to be fitted. Fitting uses no guitar and no test material.

**Format control:** SONICS AI songs ship as 16 kHz mono MP3 at about 35 kbps. For the 16 kHz detectors every file, human or AI, is therefore encoded to that same format first. A no-MP3 run is kept as a check.

## Units

- Clip level: each EGDB clip (10-62 s, n = 240). 5 s models: mean and max over windows. Fourier: whole clip.
- 120 s models: clips are joined into 120 s medleys (disjoint, same order in every condition). EGDB clips are too short otherwise, and zero-padding is unsafe because short songs in SONICS are mostly AI.
- Mixes: medley over drums + bass + vocals of a MUSDB18-HQ test song, guitar at 0 and -6 LU relative to the backing.

## Gate

Do not read test results unless the detector flags at least 80% of its AI controls and at most 10% of human controls at threshold 0.5.
A detector that fails the gate is reported, but not used for conclusions.

## Analysis

- Flag rate at 0.5 and at the threshold that catches 95% of AI controls. Wilson 95% intervals.
- Primary: `nam_x` vs `conv_x`, exact McNemar, Holm-corrected over the three tones within a detector.
- Also: 95% interval for the paired rate difference (Newcombe). "No effect" is claimed only if that interval stays below +5 points; a non-significant test alone is not enough.
- Score shift: median paired difference in logit score, bootstrap interval, Wilcoxon test.
- `rig_x` vs `conv_x` is secondary, because the tone differs too.

## Changes from the original plan

| Plan | Here | Why |
| --- | --- | --- |
| Human controls from the SONICS test split | FMA (held-out) and MUSDB | SONICS ships only YouTube IDs for human songs |
| 20 + 20 controls | about 100-150 per class | a 95% threshold from 20 songs rests on one song |
| Build if a neural condition is flagged >=10% overall | Only the difference from control counts | a detector that flags all solo guitar would pass the 10% rule without neural processing playing any part |
| ToneX | not run | not installed; needs its app and an account |
| Splice pairs | pipeline ready, not run | needs a Splice subscription |
| Own takes | pipeline ready, not run | needs recordings |
| 40 mixes | 50 pairs per tone and level | all MUSDB test songs |

## Later changes

- **21 Dec, before scoring test conditions:** clips form 47 medleys, not 50, so three of the 50 mixes reuse a medley.
- **21 Dec, before scoring test conditions:** controls are also scored as 30 s excerpts, to set 95%-recall thresholds for clip-length audio.
- **21 Dec, before scoring test conditions:** `conv_crunch` uses Emissary's clean channel at full gain. The planned Cypress TT-15 passed audio through unprocessed.
- **21 Dec, after the control gate:** the 5 s models with *max* aggregation fail the gate (22-63% of human songs flagged). They are reported, not used for conclusions.
- **21 Dec, before scoring test conditions:** DAC was planned as a second codec and dropped: it runs slower than real time on this machine. `fourier_codec` therefore knows one decoder only.
- **21 Dec, 23:12, after seeing the 50-mix results:** 50 mixes cannot settle question 3 under the 5-point rule (best possible interval is about +/-7 points), and
  `fourier_sonics` leans +10 points at high gain (-3 to +23). The 100 MUSDB *train* songs are added as an extension, with the analysis unchanged. Because this was decided
  after seeing results, the original 50, the new 100 and the pooled 150 are reported separately. Each medley is then used about three times, so pooled intervals are also
  checked with a bootstrap that resamples medleys.
- **21 Dec, 23:14, after seeing the control results without the MP3 step:** matching everything to the SONICS MP3 format *lowers* false flags on full-quality human mixes
  (MUSDB, 120 s models: gamma 22% -> 6%, alpha 12% -> 0%). The main tests may therefore understate what a full-quality upload would get. Clips, mixes and the 30 s controls are
  scored again with resampling to 16 kHz only (`*_raw`), with the same gate, the same paired tests and the same 5-point rule. The MP3-matched run stays primary for the SONICS models.
- **21 Dec, 23:14, correction:** *max* aggregation is gated separately at each length. At 30 s `spec_g5_max` passes (9.2% of human controls flagged) and `spec_a5_max` fails (17.5%).
  At 120 s both fail. Conclusions about clips therefore include `spec_g5_max`.
- **Follow-ups added on 21 Dec, before any of them was scored** (exploratory, not part of the three questions):
  - **A, stem separation:** true MUSDB stems vs the same stems separated by HTDemucs, which upsamples with transposed convolutions. If the Fourier account is right, these can be flagged although NAM is not.
  - **B, length:** human and AI songs cut to 15-110 s, then zero-padded or looped to 120 s.
  - **C, generation:** MusicGen-small continues human guitar clips. An open stand-in for Splice Variations, not the same model, so it does not answer question 2.
  - **D, composition:** see `COMPOSITION_PROTOCOL.md`. First run void (two script faults), corrected and re-run, then confirmed on new pairs, 22 Dec.
- **21 Dec, 23:55, exploratory, after seeing follow-ups A and C:** two added checks. (1) Whether HTDemucs leaves peaks at the frequencies its strides predict, although no detector
  flags it. (2) Whether a detector *fitted for the job* can tell NAM from the amp, HTDemucs from true stems, and EnCodec from clean guitar: same features and model as the Fourier
  detectors, 5-fold cross-validation with every version of a clip or song in the same fold. Reported as AUC and as the share of pairs ranked correctly (50% = chance).
- **22 Dec, 00:12, extension result:** 96 of the 100 extra songs were usable. Four MUSDB "Music Delta" tracks last under 20 s and mixes start 20 s in, so they had no backing. Pooled n = 146
  (files and code still say "pooled 150"). Where a detector flagged nothing, the medley bootstrap collapses to 0-0; read the Newcombe interval there.
- **22 Dec, 00:24, full-quality repeat:** same conclusions. For detectors that pass the gate, the largest upper bound is +2.4 points on clips and +4.0 on mixes (medleys, n = 47, remain too few).
  Without the MP3 step `spec_g5_max` fails the clip gate (12.5% of human controls flagged), so both *max* variants are out there.
- **22 Dec, afternoon, post-audit technical fixes (logged and committed after baseline commit `4a86e37`):**
  1. **True-peak ceiling (-1.0 dBFS):** `normalise()` previously targeted -14 LUFS linearly with no peak cap, leaving float peaks above 0 dBFS on dynamic clips (`di` and `conv_clean` up to +11.5 dBFS) and producing `NaN` on silent stems (`Skelpolu - Resurrection` `true_vocals`). Linear gain is now capped at -1.0 dBFS (`0.891`, zero nonlinear limiter distortion) with a silence guard.
  2. **Full-length backing filter (>=140 s):** Eleven MUSDB songs (`PR - Oh No` in `musdb` and ten in `musdb_train`) lasted between 25 s and 125 s, so `20-140 s` silently zero-padded the backing track and left solo guitar playing alone for 15-114 s. `songs()` now requires >=140 s of raw PCM audio on all three backing stems, leaving 49 test + 86 train = **135 unpadded 120 s mixes** (and 49 complete HTDemucs songs).
  3. **Fourier 16 kHz passband (1-7 kHz), physical ~27 Hz envelope window, and grouped-CV regularisation:** LAME `-ar 16000 -q:a 4` places a brickwall low-pass cliff at ~7.26 kHz, which previously created an artificial +5 dB envelope-edge spike in `1-8 kHz` fingerprints (inflating `fourier_sonics` conventional-mix false flags to 25% and acting as the 97-100% shortcut in `fourier_sonics_nomp3`), while a fixed 10-bin window at 16 kHz was only 9.8 Hz wide. Restricting `fourier_sonics` to `1-7 kHz`, matching the ~27 Hz physical envelope width (`28` bins at 16 kHz, `10` at 44.1 kHz), and selecting `C` by song-grouped 5-fold CV cut `fourier_sonics` MUSDB control false flags from 14.3% to 2.0%, raised 30 s AI recall from 90.0% to 99.3%, and reduced conventional-mix false flags to 3-9%.
  4. **Added `spec_g5` to mixes/medleys/Demucs, multiplicity-adjusted Newcombe intervals, and dry-DI mains/USB grid check:** `spec_g5_mean` is now scored alongside `spec_a5_mean` on mixes and Demucs; `analyse.py`, `extension.py` and `raw_analysis.py` report simultaneous Bonferroni family-wise Newcombe intervals (`alpha = 0.05 / 3` over the three tones) and one-sided 95% non-inferiority bounds; and `check_demucs_peaks.py` verifies that the small shared comb lines in `egdb_di` are 60 Hz odd AC mains harmonics (`120k + 60 Hz`, z = 9.47) and 2 kHz USB clock lines (z = 7.25).
- **22 Dec, evening, Stage A (exploratory, see `STAGE_A_FORENSICS.md`):** no rule was fixed in advance. The first comb attribution called 51% of dry human guitar and 18% of human FMA songs "neural".
  It was rewritten with thresholds set on FMA train songs and odd-numbered guitar clips, then scored once on the rest. Four controls were added after seeing the first results
  (`src/check_stage_a.py`): an equal number of MP3 generations, plain codecs, easier inserts, and other wobbles.
