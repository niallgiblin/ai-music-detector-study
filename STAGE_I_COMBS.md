# Stage I: two comb mistakes of WhyFlagged

29 Dec 2026. Rules and predictions were written first: [STAGE_I_PROTOCOL.md](STAGE_I_PROTOCOL.md).

## Answer

**One new rule went in, the other failed its test.** WhyFlagged made two mistakes in Stages G and H:

1. **It says human songs carry a decoder's comb.** One cause is found and mostly fixed: time-stretching. Others remain.
2. **It calls ACE-Step 1.5 songs mains hum.** Not fixed. A rule that recognised 72% of unseen songs also accused too many human ones.

## Time-stretching: fixed for one common kind

Software that stretches audio with a phase vocoder leaves a regular comb, with no AI in it. WhyFlagged 0.3.1 took it for a neural decoder. Its comb is twice as dense as a stem separator's, and the new rule looks for that.

| Files | Said to carry a decoder's comb, before | Now |
| --- | ---: | ---: |
| 80 stretched files (40 new human songs, `librosa`, default window of 2048 samples) | 57 | **1** |
| 40 stretched files, window of 1024 samples | 37 | 37 |
| 393 new human songs, not stretched | 1 | 1 |
| 200 electronic songs of Stage H | 4 | 3 |

- **They now get a note, "typical of time-stretching",** and no warning.
- **A window of 1024 samples leaves the same comb as the separator HTDemucs.** No rule on the comb can tell them apart, so the text for it names both.
- **Rubber Band and Pedalboard left no such comb** in a first try on 12 songs.
- **What it cost:** one of 49 BigVGAN vocals and one of 40 Udio songs from 2025 are now called time-stretching.
- **Three of the four Stage H songs still get the decoder label.** Why is not known. "Ethyl Punks" looks just like separator output.

## ACE-Step 1.5: the rule failed

Its comb differs from hum: teeth at multiples of 250 Hz are higher, or there are teeth between the multiples of 50 Hz. Two versions of a rule were tested, each on songs it had never seen.

| | First version | Second version | Needed |
| --- | ---: | ---: | --- |
| Songs by others | **37 of 100** | 108 of 150 | half |
| The same as 192 kbps MP3 | 51 of 100 | 121 of 150 | 40%, then half |
| Files with 50 Hz hum or buzz | 0 of 391 | 1 of 402 | at most 1% per set |
| New human songs | 1 of 393 | 1 of 393 (seen before) | at most 1% |
| Older human test files | not run | **10 of 871 (1.15%)** | at most 1% |

- **It failed by two files,** but the ten are not spread evenly. All are songs with a held synth chord added: 10 of 240, or 4.2% (95% interval 2.3 to 7.5%). In the other 631 files there was none.
- **The songs used for choosing the rule had no added chords.** That gap was mine. A held chord can make the comb just as uneven.
- **The second version names 60 of the first 100 songs,** which it was chosen on, and 72% of the 150 new ones. That gap may be chance (p = 0.05).
- **There is no third version,** as the protocol says. The tool still calls this comb hum, and its text says that most ACE-Step 1.5 songs get that label: 218 of 280 in this study.

A next try would need a different idea, for example whether the comb goes on when the music stops, and new songs with held notes.

## How the predictions did

| Prediction | Result |
| --- | --- |
| 1. The first ACE-Step rule names 60 to 85% of songs by others | **Wrong.** 37% |
| 2. No file with hum and at most one human song gets its label | **Right.** 0 and 1 |
| 3. Stretched files with a decoder label fall from over 70% to under 5% | **Right.** 71% to 1% |
| 4. False decoder labels in new electronic songs are halved at best | **Right,** but there was only one, and it stayed |
| 5. The second rule names 55 to 65% as WAV, 70 to 80% as MP3 | **Too low.** 72% and 81% |

## Limits

- **All ACE-Step songs by others are instrumental,** 30 s long, and from one collection: ten kinds of music, prompts in five languages.
- **Only one stretching program was tested on new songs,** with stretches from 0.8 to 1.4. A real song has stretched loops in a mix, which is harder to see.
- **The amp guitars were only partly new.** The dry takes behind them had been used for choosing the rules.

```bash
.venv/bin/python src/stage_i.py pull && .venv/bin/python src/stage_i.py rest
.venv/bin/python src/stage_i.py test && .venv/bin/python src/stage_i.py known && .venv/bin/python src/stage_i.py summary
.venv/bin/python src/check_whyflagged.py
```
`test` runs the engine that was tested, with both rules (`src/stage_i_tested.patch`). The other two run WhyFlagged as it is.
Tables: [summary](results/stage_i_summary.csv), [every file](results/stage_i/), [first version](results/stage_i/v1/), [older test files with both rules](results/stage_i_validation.csv), [Stages G and H again](results/stage_i_known.csv).
