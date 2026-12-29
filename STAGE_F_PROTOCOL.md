# Stage F protocol: how often does an inaudible change flip a verdict?

Written 28 Dec 2026, before any score below was computed. Later changes are dated at the bottom.

## Why

Stage E found by accident that two human songs change their verdict under changes nobody can hear. How often that happens has never been measured.

**Already seen:** the two songs from Stage E ("Motor Tapes - Shore" and FMA 075692, both on AST 60 s), and a timing test on the same two songs while this was being planned. That test showed a mistake in Stage E:
the 16 kHz copies that the study stores are `round(y * 16384)`, which has the step size of **15** bits, not 16. "Motor Tapes - Shore" scores 0.10 in full precision, 0.67 from the stored copy, and 0.23 with true 16-bit rounding at 16 kHz.
So what flipped it was the study's own storage. The stored copy is therefore tested as a condition of its own.

## Material and detectors

The 195 human songs with scores from all nine detectors at 120 s (60 FMA, 135 MUSDB mixes), rebuilt from source. The nine detectors, threshold 0.5, as in Stage B and D.

## Changes

Each is compared with the same song in full precision (float32, soxr VHQ to 16 kHz).

| Name | Change | Detectors |
| --- | --- | --- |
| `round16` | the finished 44.1 kHz audio rounded to 16 bits | all nine |
| `dither16` | the same with TPDF dither | all nine |
| `gain` | -0.1 dB, after loudness normalisation | all nine |
| `trip48` | to 48 kHz and back (soxr VHQ) | all nine |
| `poly` | `scipy.signal.resample_poly` instead of soxr to get to 16 kHz | the seven that listen at 16 kHz |
| `store15` | the study's stored 16 kHz copy (15-bit steps) | SpecTTTra and AST 60 s, which were scored from it |
| `dither16b` | `dither16` with other random numbers | all nine |
| `repeat` | nothing: the same audio scored again, first 20 songs | all nine |

The first four are **file changes**: what an artist does to a file by exporting it again. `poly` and `store15` are choices on the detector's side. `dither16b` shows whether dither flips are chance. `repeat` must give 0 flips and no difference above 0.001, or the rest cannot be read.

Second check: `store15` must reproduce the stored SpecTTTra and AST 60 s scores within 0.01. Exceptions are listed.

## Measures

- **Main result, per detector:** the share of songs whose verdict differs from the full-precision verdict under at least one of the four file changes, with a Wilson 95% interval.
- A detector is called **unstable** if that is 2% or more (4 of 195 songs).
- Of the songs flagged in full precision, how many lose the flag under at least one file change; of the others, how many gain one.
- Songs whose status "flagged by at least one of nine" changes under at least one file change.
- Direction: exact McNemar per change, Holm over the four file changes within a detector.
- Size: median and 95th percentile of the score difference.
- **Which songs flip:** flips by full-precision score, over all detectors. `whyflagged explain` calls a flag close to the limit at 0.7 or less. That limit holds up if at least 90% of the flags lost under file changes scored 0.7 or less.

## Predictions

1. AST 60 s is unstable, and flips more songs than any other detector.
2. `lofcz`, `fourier_codec` and `cepstral_codec` flip no song.
3. No SpecTTTra model is unstable: the 35 kbps MP3 step hides changes this small.
4. `store15` flips more AST 60 s verdicts than `round16`.
5. Dither and rounding raise AST 60 s scores more often than they lower them.

## Changes to this protocol

- **28 Dec 2026, after the results of the eight detectors, so exploratory:** `fourier_sonics` was the only one of them that is unstable. To find out why, it was scored again without its MP3 step, after rounding and after the volume change (`check_fragility.py mp3`).
