# Stage E: which part of a song made the detector flag it?

28 Dec 2026. Rules, predictions and dated changes: [STAGE_E_PROTOCOL.md](STAGE_E_PROTOCOL.md).

## Why this stage

WhyFlagged does not explain ordinary false flags. Of 195 human songs with scores from all nine open detectors, 26 are flagged by at least one:

| Human songs | Songs | WhyFlagged warned "could cause a flag" | WhyFlagged said nothing at all |
| --- | ---: | ---: | ---: |
| Flagged by at least one detector | 26 | **0** | 20 |
| Not flagged | 169 | 2 | 117 |

Its warnings cover real hazards (silence, low-bitrate files, decoder combs), but finished songs get flagged for other reasons. So this stage asks the detector instead of the file:
swap one part of the song for the same part of an ordinary human song, and see how the score moves.

## Answers

| Question | Answer |
| --- | --- |
| Can part-swapping find what pushed a flag up? | **Yes, for frequency ranges and stems.** Swapping the blamed parts lowers the score more than swapping random ones, with replacement songs the method had not used. |
| Can it point at a moment in the song? | **Seldom usefully.** The blamed windows beat random ones, but only 5 of 28 flags are local. The cause usually runs through the whole song. |
| Is the explanation about the song, or a habit of the detector? | **Both.** |
| Are these flags solid? | **Many are not.** 16 of 28 score below 0.7, and for two of them the inaudible rounding in the study's own stored copies decides the verdict. |

![Effect of each part on the 28 flags](figures/stage_e_parts.png)

Each row is one flag. Colours are relative to the strongest part of that song, so rows cannot be compared in size.

## The main test

The parts with the largest effects against random parts of the same number, on the 28 real flags. Change in log-odds: larger means the score fell further.

| Split by | Flags | Blamed parts | Random parts | Blamed parts better | Flag cleared, blamed / random | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequency (2 of 7 bands) | 28 | 6.6 | 3.8 | 27 of 28 | 95% / 77% | < 0.001 |
| Stem (1 of 3) | 22 | 5.4 | 2.4 | 19 of 22 | 92% / 59% | < 0.001 |
| Time (3 of 12 windows) | 28 | 3.8 | 2.4 | 25 of 28 | 81% / 65% | < 0.001 |

- **Random parts clear most flags too.** Putting any quarter of ordinary human music into a flagged song usually helps. The method ranks the parts. It does not show that one part alone is to blame.
- The 28 flags come from 26 songs, so two songs count twice.

## Known answers

AI parts planted in human songs. 0.5 is guessing, 1 is perfect. The limit for time was 0.80.

| Detector | Time | Frequency |
| --- | ---: | ---: |
| SpecTTTra alpha 5 s | 1.00 | 0.85 |
| Fourier, Suno/Udio-fitted | 0.87 | 0.82 |
| AST 60 s (6 hybrids, the others 12) | 0.85 | 0.78 |
| SpecTTTra gamma 120 s | 0.79 | 0.89 |
| SpecTTTra alpha 120 s | 0.78 | 0.81 |

Time passes on average (0.86). Taken one by one, the two 120 s models fall just short. The frequency scores include planted bands that a detector does not listen to. For the Fourier detector, whose range is known, the top band was right in all 8 hybrids with a planted band it can hear.

## What the detectors react to

- **Drums, more often than vocals.** Drums have the largest effect in 15 of 22 flags, vocals in 6, bass in 1.
- **The Fourier detector** reacts most to 1-2 kHz in five of its six flags.
- **AST 60 s** leans on 2-3.5 kHz and 5-8 kHz.

**Song or habit?** Added after the results were seen. I swapped the two bands that the same detector usually blames in its *other* flags.
They were the song's own top bands in 10 of 27 flags. In the other 17, the song's own bands lowered the score further in 12 (5.8 against 4.6, p = 0.04). For the 7 flags whose top stem is not drums, that stem beat drums every time.

## Inaudible changes can flip a verdict

Found while checking that the flags could be reproduced.

| Same audio, "Motor Tapes - Shore" | AST 60 s (flagged above 0.5) |
| --- | ---: |
| Full precision | 0.10 |
| The study's stored 16 kHz copy (15-bit steps) | **0.67** |
| Rounded to true 16 bits, at 16 kHz | 0.23 |
| Full precision with noise at -96 / -90 / -80 dBFS | **0.52 / 0.85 / 0.89** |

**Corrected 28 Dec 2026:** this table used to call the stored copy "rounded to 16 bits". The study stores `round(y * 16384)`, whose steps are twice as large as those of 16-bit audio. True 16-bit rounding does not flip this song.

On the Fourier detector the rounding in the stored copies moved scores by up to 0.18 and cleared one of six flags. So it decided the verdict for two songs, once in each direction. How often inaudible changes flip a verdict in general is measured in [Stage F](STAGE_F_INAUDIBLE.md): seldom, except on that Fourier detector.

## How the predictions did

| Prediction | Outcome |
| --- | --- |
| 1. Time finds planted AI sections (0.80 or more) for every detector | **Wrong for two of five:** 0.79 and 0.78 |
| 2. Most real flags are not local | **Held:** 23 of 28 |
| 3. Bands below 1 kHz have no effect on the Fourier detector | **Held, after a fix.** The first version gave them up to 0.94. That exposed a fault in the design, which was replaced before the main test was looked at |
| 4. Vocals are the strongest stem most often | **Wrong:** drums are |

## The command: `whyflagged explain`

Built after the results above ([how to use it](whyflagged/README.md#explain-a-flag)). It splits by frequency and, if you have them, by stem. It leaves out time, and the Fourier detector, because the tool carries no trained weights.

The music used above may not be redistributed, so the command ships twelve other songs under CC BY. A stem is swapped for ordinary full music at the same level.
Both changes needed a new test, on the 22 flags of SpecTTTra and AST 60 s, with rules fixed beforehand. One flag did not come back, which leaves 21:

| Split by | Flags | Blamed parts | Other parts | Blamed parts better | Flag cleared, blamed / other | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequency (2 of 7 bands) | 21 | 7.2 | 4.7 | 20 of 21 | 99% / 83% | < 0.001 |
| Stem (1 of 3) | 16 | 7.4 | 4.1 | 16 of 16 | 100% / 77% | < 0.001 |

- **Both splits passed and are in the command.** In the one case where the blamed bands did no better, it said by itself that nothing stands out.
- **The answer depends on the replacement music.** The strongest band was the same as in the first test in 13 of 21 flags, the strongest stem in 11 of 16.
- **AST 60 s changes its mind over the resampler.** The command converts to 16 kHz with other software than the study. All 14 SpecTTTra flags came back, 13 of them within 0.05. On AST 60 s, "Motor Tapes - Shore" went from 0.67 to 0.18 and lost its flag, and FMA 075692 went from 0.58 to 0.82.

**Finding music that may be shipped** took care. The FMA catalogue and the songs' own tags often disagree: of the first 36 songs that the catalogue puts under CC BY, only 8 say so in the file. The twelve songs have the same licence in both places.

## What this means for WhyFlagged

- **Frequency and stems have earned a place.** Time should be shown only when a flag is local.
- **It has to run the detectors,** so it is on the command line and not on the web page. A song with stems takes about 25 seconds on SpecTTTra and 3 minutes with AST 60 s.
- **It would say why an *open* detector reacted,** not why a distributor did. It would also show someone what to change to get past one.

## Limits

- 28 flags, of which 24 come from three detectors. SpecTTTra alpha 120 s has one.
- The MUSDB mixes contain drums, bass and vocals only, as in the rest of the study.
- Swapped stems do not fit the song musically, which may itself move the score.
- How stable the time effects are was checked for the Fourier detector only: two runs shared half of their top three windows.

## Reproduce

```bash
.venv/bin/python src/check_explain.py coverage                       # what WhyFlagged says about the 195 songs, 1 min
.venv/bin/python src/check_explain.py audio
.venv/bin/python src/check_explain.py run spec_g120 spec_a120 spec_a5_mean fourier_sonics
.venv/bin/python src/check_explain.py run ast60                      # 45 min
.venv/bin/python src/check_explain.py stems                          # 10-15 min
.venv/bin/python src/check_explain.py habit && .venv/bin/python src/check_explain.py summary
(cd src && ../.venv/bin/python figures_stage_e.py)
.venv/bin/python src/explain_music.py                                # chooses and builds the shipped songs
.venv/bin/python src/check_explain.py tool spec                      # then: tool ast (25 min), tool summary
```
