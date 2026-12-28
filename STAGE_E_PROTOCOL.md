# Stage E protocol: which part of a song made the detector flag it?

Written 28 Dec 2026, before any attribution was computed. Known at that point: which songs are flagged, their scores, and what WhyFlagged says about them. Later changes are dated at the bottom.

## Why

195 human songs have scores from all nine detectors at 120 s (60 FMA, 135 MUSDB mixes of drums, bass and vocals). 26 are flagged by at least one, 28 flags in all.
WhyFlagged gave a "could cause a flag" warning for none of the 26, and said nothing at all about 20. It measures the file, not the detector's decision.

## Method

Swap one part of the song for the same part of an ordinary human song and score it again. **Never mute:** the study showed that silence alone raises SpecTTTra's score.

| Axis | Parts | Swap |
| --- | --- | --- |
| Time | 12 equal windows (10 s, or 5 s for `ast60`, which hears 60 s) | 20 ms crossfade |
| Frequency | 7 bands: 0, 200, 500, 1000, 2000, 3500, 5000, 8000 Hz | smooth filters that add up to the original |
| Stem (MUSDB only) | drums, bass, vocals | the donor's same stem at the same RMS level, then the usual loudness and MP3 steps |

- **Effect of a part:** the average change in the detector's log-odds when that part is the song's own instead of the donor's. Time and frequency use a 16-run Hadamard design and its mirror image (32 scores), so all parts are measured at once and against many states of the rest. Stems use all 8 combinations.
- **Donors:** 16 human songs that no detector flags and that score below 0.2 on each of the five detectors with flags. Eight (A) are used to compute effects, the other eight (B) only to check them.
- **Repeats:** the design runs four times for SpecTTTra and Fourier, once for `ast60`, which is about 60 times slower.
- Audio is rebuilt from source in full precision. The 16-bit cache changes the Fourier score by up to 0.18.

## Checks, and what counts as a pass

1. **Reproduction.** All 28 flags come back within 0.01 of the stored score.
2. **Known answer.** Hybrids of an unflagged human song with an AI song in 4 neighbouring windows, or in 3 neighbouring bands. Do the AI parts get the largest effects? Time passes at a mean AUC of 0.80 or more. Frequency is reported without a limit, because a detector may ignore a band even when it is AI.
3. **Real flags.** Swap the 3 windows (or 2 bands, or 1 stem) with the largest effects for donors B, and compare with random parts of the same number. An axis passes if the top parts lower the log-odds more than random ones over the 28 flags (paired Wilcoxon, one-sided, p < 0.05, Holm over the three axes).

**An axis goes into the tool only if it passes check 3, and time also check 2.** The per-detector split is described, not tested: some detectors have only one to three flags.

A flag is called **local** if swapping its top 3 windows clears it for at least half of donors B, and random windows do not.

## Predictions

1. Time passes check 2 for every detector.
2. Most real flags are not local: the cause runs through the whole song.
3. For `fourier_sonics`, bands below 1 kHz have no effect, because it does not look there. This also tests the code.
4. On MUSDB, vocals are the stem with the largest effect more often than drums or bass.

## Changes

- **28 Dec 2026, before any effect was computed:** the hybrids in check 2 use one repeat of the design for every detector. It saves time and makes the check stricter, since real songs get four.
- **28 Dec 2026, after the first Fourier run, before its swap test (check 3) was looked at:** the effects of frequency bands are now Shapley values (random orders, each also in reverse, 10 pairs; 3 for `ast60` and hybrids).
  Prediction 3 exposed the reason: bands below 1 kHz, which the Fourier detector cannot hear, came out at up to 0.94 log-odds. The filters do not leak (swapping only those bands moves the score by at most 0.06).
  The Hadamard design lets interactions between the audible bands spill into the others: over two runs the spread in the 0-500 Hz bands was 0.88, against 0.004 with Shapley values, and the top two bands agreed 92% against 100%.
  Time keeps the Hadamard design. There the two runs agreed better with it (top 3 windows shared 50% against 39%), though neither repeats well for this detector.
- **28 Dec 2026, before any `ast60` time or band run and before check 3 was looked at:** `ast60` gets 16-bit audio, as in the stored scores. In full precision one of its eight flags disappears:
  "Motor Tapes - Shore" scores 0.10, and 0.67 once rounded to 16 bits. The stem swaps for `ast60` were redone for this reason. The other four detectors keep full precision, which matches their stored scores.
