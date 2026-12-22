# Composition pre-check: protocol

Written 21 Dec 2026, before any piece was generated or scored.

**Question.** Can a note-level detector tell AI-written guitar parts from human ones, and does the signal survive once common material is excluded?

**Why a pre-check.** The plan's full test needs someone to play the AI parts and transcribe the recordings. This version stays in MIDI, so it is a
*best case* for the detector: no performance, no transcription errors. If the signal is weak here, the full test is not worth the playing time.

**Material.** Guitar tracks (General MIDI 24-31) from Lakh MIDI. The generator (Anticipatory Music Transformer, small) was trained on files whose
hash starts with 0-d. Human parts come only from hash `f`, which it never saw. One part per file.

**Paired design.** Each human part is cut into a 5 s prompt and the 15 s that follow. The model continues the same prompt for 15 s, on the same
instrument (top-p 0.98). So each AI part has a human twin with the same opening. Target: 120 pairs.

**Commonness, fixed in advance.** Reference corpus: guitar parts from training-split files.
- `ngram`: share of the part's 4-note patterns (three successive pitch steps of the top line) found in at least 20 reference files.
- `chord`: share of its chord changes (pitch-class sets, transposed to a common root) found in at least 20 reference files.
- `commonness` = mean of the two. **Cut-off = the median commonness of human guitar parts from hash `e`**, a third, separate set.
  Below the cut-off counts as distinctive.

**Detectors.**
- `self`: mean log-likelihood per note under the small model that generated the AI parts (most favourable case).
- `other`: the same under the medium model (more realistic: the detector does not own the generator).

**Reported.** ROC AUC with bootstrap 95% interval for all pairs and for distinctive parts only; false-positive rate on human parts at the threshold that
catches 80% of AI parts; and the rank correlation between commonness and likelihood on human parts (the plan's "catch").

**Reading.** An AUC interval that includes 0.5 among distinctive parts means no demonstrated signal there.

---

## Correction, 22 Dec 2026, about 02:10 (after seeing the first run, before the second)

The first run is **void**. While checking its null result I found two faults in `src/night_composition.py`:

1. **Generation.** The filter that keeps the model on the prompt's instrument also blocked its REST token. AI parts could never pause for more than
   one second: 2 of 120 did, against 58 of 120 human parts. That makes AI parts denser for a reason that has nothing to do with authorship.
2. **Scoring.** The model was trained with a REST event in every gap over one second. I scored without them, which marks down any part with long pauses,
   and mostly the human ones.

First-run result, kept for the record in `results/composition_*_v1_norest.csv`: AUC on distinctive parts 0.52 (0.43 to 0.62) for `self` and 0.49 (0.39 to 0.58) for `other`.

**Second run, fixed before generating:**
- REST is allowed in generation and included in scoring. The score is the mean log-likelihood per event, where a rest counts as one event.
- Both continuations must have at least 24 notes. Before, human parts needed 24 and AI parts only 12. Pairs that fail are replaced, and the number is reported.
- Same prompts, sampling, cut-off, detectors and reading rule as above.

**Two checks added, both exploratory:**
- *Can the score react at all?* The same human parts with their pitches shuffled must score clearly lower. If they do not, a null result means nothing.
- *Is likelihood just a weak detector?* A small classifier on simple note statistics, cross-validated by pair. It is trained on this very generator, so it is an upper-end case.
  Results are given with and without the density features, because writing for one instrument with a model trained on full bands may itself change density.

---

## Second-run result and a confirmation run, 22 Dec 2026, 02:30 (written before the new pairs were generated)

**Second run, planned analysis:** no demonstrated signal on distinctive parts. AUC 0.49 (0.38 to 0.59) for `self`, 0.43 (0.33 to 0.53) for `other`.
The score does react: all 120 human parts beat their pitch-shuffled copies.

**Found by looking at the data:** the *difference* between the two models' scores separates the parts well (AUC 0.91 all, 0.94 distinctive). A score picked after seeing the
data has to be tested on new data. I also found that my MIDI parser removes overlapping and duplicate notes from human parts while the AI parts kept theirs.

**Confirmation run, fixed now:**
- 120 new pairs from hash `f` files not reached before. Same generation settings.
- Both continuations pass through the same clean-up: overlapping same-pitch notes resolved by the parser's rule, duplicates removed, notes cut at 20 s.
- **Primary score, `ratio`:** log-likelihood per event under the small model minus the same under the medium model. Higher = AI. It needs the generator itself.
- **Secondary score, `outsider`:** minus the pitch log-likelihood under the medium model alone. Higher = AI. It does not need the generator. The direction was chosen on the second run.
- **Three conditions**, applied equally to prompt, human and AI parts:
  - `score`: as written.
  - `played`: every chord onset shifted by a random 20 ms (SD), each note by a further 5 ms, durations scaled by a random 20%.
  - `transcribed`: `played`, plus 10% of notes missed and 5% moved by an octave.
  These error levels are my assumptions, not measurements of a player or a transcriber.
- **Reading:** a signal is confirmed if the 95% interval (bootstrap over pairs) for AUC on distinctive parts lies above 0.5. Also reported: share of AI parts caught when 10% of human parts are flagged.
- The new pairs decide. The earlier 120, scored the same way, are shown next to them.

### Confirmation result (22 Dec 2026, 02:47)

Distinctive parts, 120 new pairs (66 human and 64 AI parts below the cut-off). Two pairs were dropped for too few AI notes, and replaced.

| Score | As written | Played | Played and transcribed |
| --- | ---: | ---: | ---: |
| `ratio` (primary) | **0.73** (0.65 to 0.81) | 0.63 (0.54 to 0.73) | 0.56 (0.47 to 0.64) |
| `outsider` | 0.61 (0.53 to 0.68) | 0.57 (0.49 to 0.64) | 0.60 (0.53 to 0.68) |
| `ratio`: AI caught with 10% of human parts flagged | 17% | 20% | 11% |

- **By the rule, the primary signal is confirmed as written**, and weakly when played. It is not demonstrated after transcription.
- **It is much smaller than the 0.94 that prompted it.** On the earlier 120 pairs the same clean-up took it from 0.94 to 0.82. Part of the original signal was overlapping and duplicate
  notes, which my parser had removed from human parts only. The clean-up removed about 16% of AI notes.
- **`outsider` is borderline.** Its intervals just clear 0.5 in two of three conditions, with no correction for testing several scores.
- Files: `results/composition_confirm.csv`, `results/composition_confirm_scores.csv`, `results/check_composition.csv`.

### Post-audit refinements: sliding-context scoring and real Basic Pitch transcription (22 Dec 2026, afternoon)

Two methodological checks were added on the same held-out pairs (`pairs.json` and `pairs_confirm.json`):
1. **Sliding 1,023-token context window (`ll()`):** About 6.1% of sequences exceeded GPT-2's 1,024-token window (`ev[:1023]`), disproportionately clipping the tail of denser AI parts (median 94.5 vs 71.0 notes). Sliding the 1,023-token window with a 171-event context overlap scores 100% of continuation events; all AUCs stay within 0.01 of the truncated run (`self` distinctive 0.494, `other` 0.439, `ratio` as-written 0.730).
2. **Actual polyphonic guitar synthesis + Spotify `basic-pitch` (`basic_pitch` condition):** Alongside the assumed i.i.d. error model (`transcribed`), each `played` pair is rendered to 22.05 kHz audio with a plucked-string physical model (Karplus-Strong with 1/5-string pluck-position comb + the study's 4x12 V30 cabinet IR) and transcribed back to MIDI with Spotify's ONNX `basic-pitch` model (`onset_threshold=0.5, frame_threshold=0.3`). On distinctive confirmation pairs (`n = 66` human, `64` AI), real `basic-pitch` transcription reduces **`ratio` to AUC 0.530 (0.435 to 0.624; 10.9% caught at 10% human false flags)** and **`outsider` to AUC 0.526 (0.454 to 0.601)**—both indistinguishable from chance. Structured polyphonic guitar-transcription errors (harmonic octave/twelfth ghosts and merged chord voicings) erase even the borderline pitch trace that survived i.i.d. simulated errors.
