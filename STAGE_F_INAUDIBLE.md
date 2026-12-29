# Stage F: do changes nobody can hear flip a verdict?

29 Dec 2026. Rules and predictions were written first: [STAGE_F_PROTOCOL.md](STAGE_F_PROTOCOL.md). 195 human songs, nine open detectors.

## Answer

**Seldom. Eight of nine detectors are steady, and one is not.** Each song was scored in full precision, and again after four changes: rounding to 16 bits, rounding with dither, 0.1 dB less volume, and a trip through 48 kHz and back.

| Detector | Flagged | Verdict flips under any of the four | 95% interval |
| --- | ---: | ---: | ---: |
| **Fourier, fitted on Suno/Udio** | 6 | **12 songs (6.2%)** | 3.6-10.4% |
| SpecTTTra gamma 120 s | 10 | 1 song (0.5%) | 0.1-2.8% |
| AST 60 s | 7 | 0 | 0-1.9% |
| SpecTTTra alpha 5 s | 3 | 0 | 0-1.9% |
| SpecTTTra alpha 120 s | 1 | 0 | 0-1.9% |
| SpecTTTra gamma 5 s, both codec-fitted detectors, lofcz | 0 | 0 | 0-1.9% |

- **On the unstable one, a flag means little by itself.** It lost 5 of its 6 flags under at least one change, and flagged 7 other songs instead. Flips go both ways, so no change makes a song safer.
- **Volume matters most there:** 0.1 dB flipped 10 songs, rounding 5, dither 2, the trip through 48 kHz none.
- **Flags above 0.7 held.** All 5 lost flags had scored 0.66 or less. None of the 12 flags above 0.7 was lost, on any detector.

## Why that detector?

**Its MP3 step.** This part was added after the results, so it is exploratory. The detector first turns every song into a 35 kbps MP3. Scored without that step:

| Fourier, fitted on Suno/Udio | Flips after rounding | Flips after 0.1 dB |
| --- | ---: | ---: |
| With the MP3 step | 5 | 10 |
| Without it, same weights | 1 | 0 |
| Without it, weights fitted for that | 0 | 0 |

The likely reason is that a tiny change makes the encoder drop other details, and this detector looks at fine peaks. The SpecTTTra models hear the same MP3s and hardly react.

## What Stage E had wrong

Stage E found a song, "Motor Tapes - Shore", whose AST 60 s verdict seemed to hang on 16-bit rounding. It was the study's own storage format, which has steps twice as large. That format flips this one song of 195, and real 16-bit rounding flips none. Another resampler inside the detector flips one song too, a different one ("Chris Durban - Celebrate", 0.10 to 0.57).
`whyflagged explain` used to warn that rounding can flip a score near the limit. That is corrected: none of the 21 flags from its detectors was lost, and 10 of them were near the limit (0.7 or less).

## How the predictions did

| Prediction | Result |
| --- | --- |
| 1. AST 60 s is unstable and flips the most songs | **Wrong.** It flips none |
| 2. lofcz and the two codec-fitted detectors flip none | **Right** |
| 3. No SpecTTTra model is unstable (2% or more) | **Right.** 1 song in 4 x 195 |
| 4. The study's storage flips more AST verdicts than 16-bit rounding | **Right, by one song:** 1 against 0 |
| 5. Rounding and dither raise AST scores more often than they lower them | **Right in direction,** clear only for dither: 72 against 45 (p = 0.02), rounding 56 against 43 (p = 0.23) |

## Limits

- Only human songs. AI songs near the limit were not tested.
- Only tiny changes to the file. A new MP3 or a streaming service changes much more.
- Repeating a score gave the same number every time, so the flips come from the changes and not from chance.
- Audio stored the study's way gives the study's old scores again, within the 0.01 set in the protocol, except for one song on each 5 s SpecTTTra model (0.017 and 0.016).

```bash
.venv/bin/python src/check_fragility.py fast && .venv/bin/python src/check_fragility.py ast && .venv/bin/python src/check_fragility.py summary
.venv/bin/python src/check_fragility.py mp3
```
Tables: [changes](results/stage_f_changes.csv), [detectors](results/stage_f_detectors.csv), [every score](results/stage_f_scores.csv).
