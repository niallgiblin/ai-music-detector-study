# Stage H: is human electronic music flagged more often?

29 Dec 2026. Rules and predictions were written first: [STAGE_H_PROTOCOL.md](STAGE_H_PROTOCOL.md). 400 songs from the Free Music Archive, all from before AI song generators existed, one per artist.

## Answer

**No. It was flagged less often, if anything.** At least one of nine open detectors flagged 8 of 200 electronic songs (4%) and 16 of 200 others (8%).
The difference is -4 points, with a 95% interval from -9.0 to +0.8 (p = 0.14). So a rise of more than about one point is unlikely.

| Detector | Electronic (200) | Other (200) |
| --- | ---: | ---: |
| Any of the nine | **8** | **16** |
| Fourier, fitted on Suno/Udio | 2 | 11 |
| AST 60 s | 4 | 0 |
| SpecTTTra alpha 120 s / gamma 120 s | 2 / 1 | 2 / 0 |
| SpecTTTra alpha 5 s / gamma 5 s | 1 / 1 | 3 / 0 |
| Cepstral, fitted on a codec | 1 | 0 |
| Fourier fitted on a codec, lofcz | 0 | 0 |

No single detector differs significantly after correction. The nearest is the Suno/Udio Fourier detector, which flags *other* music more (p = 0.02, 0.18 corrected).

By genre, of 40 each: chip music 3, synth pop 2, industrial and goth 2, techno and house 1, drum & bass and breaks 0. That is too few to compare genres.

## What it means for WhyFlagged

- **It named a decoder in 4 of 200 electronic songs, and in none of the 200 others.** That is a false accusation in 2% (95% interval 0.8 to 5.0%), where earlier tests on human audio had none. All four carry a comb at 43.07 Hz, which is 44,100 / 1024. Two are far above the limit. Audio software often works in blocks of 1024 samples, which might be the cause; that was not tested. The text for this comb now mentions these songs. **Later the same day:** [Stage I](STAGE_I_COMBS.md) found that time-stretching leaves such combs. That explains one of the four, and WhyFlagged 0.4.0 names it.
- **It called a comb "unidentified" in 40 electronic songs against 9 others,** 19 of them chip music. Held synthetic tones do that, and the tool says so.
- **It still does not explain most false flags.** `scan` gave a warning for 2 of the 24 flagged songs, both times because the highs stop early.

## How the predictions did

| Prediction | Result |
| --- | --- |
| 1. More electronic songs than others are flagged | **Wrong.** 8 against 16 |
| 2. The cepstral detector flags more electronic songs, most of all chip music | **Not supported.** 1 against 0, and that one was techno |
| 3. `lofcz` and the codec Fourier detector flag at most 2% | **Right.** None |
| 4. WhyFlagged names a decoder in at most 2% | **Just right.** 4 of 200 |

## Limits

- The archive has no tag for synthwave, and does not say which songs were quantised or made without a microphone.
- The songs are from 2008-2017. Newer production styles and plugins are missing.
- **Two parts of this audit item are still open:** renders with commercial plugins (Ozone, Melodyne, Auto-Tune, ToneX), which are not installed here, and songs that a distributor really rejected.

```bash
.venv/bin/python src/stage_h.py pull && .venv/bin/python src/stage_h.py fast && .venv/bin/python src/stage_h.py ast && .venv/bin/python src/stage_h.py summary
```
Tables: [tests](results/stage_h_tests.csv), [genres](results/stage_h_genres.csv), [every song](results/stage_h_scores.csv).
