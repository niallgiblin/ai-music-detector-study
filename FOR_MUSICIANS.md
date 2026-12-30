# Will an AI detector flag my human-made music?

One page for musicians, 30 December 2026. It sums up [this study](README.md) of nine open detectors and one commercial one.

**Sometimes, yes.** At least one of the nine open detectors flagged 6% of human songs in one set of 400, and 13% in another of 195. The commercial one, ACRCloud, flagged none of 42.
Your distributor may use another detector, which the study could not test.

## What raises the risk?

| | What you do | Result on the open detectors |
| --- | --- | --- |
| **Fine** | Amp simulators and amp captures (NAM, LSTM captures, TONEX) | No meaningful rise |
| | Mastering (Ozone 12, Matchering, loud multiband limiting) | No meaningful rise |
| | Making electronic music | Flagged no more often than other music |
| **Probably fine** | Gentle tuning in Melodyne | No rise on the detector most sensitive to tuning. One other is not settled |
| | Splice Variations (AI versions of a loop) inside a mix | Almost no change in 86 pairs. As bare loops, one detector flagged 24% against 12% of the originals, which is not proven |
| **Take care** | Hard Auto-Tune | A small rise on one detector, not proven: 14 of 134 finished songs against 9 untouched, and 4 of 292 raw mixes against 1 |
| | Stems split from a song by HTDemucs | One detector flagged 14-18% of short, bare backing tracks, and none of the real ones |
| | AI voice changers (Seed-VC) | No clear rise in 49 songs, but they leave marks that are easy to find |
| | One synth chord held through the whole song | A rise on two detectors |
| **Avoid** | Sending a track through a neural audio codec (EnCodec) | With one loud guitar treated like that, two detectors flagged 15 to 21 more mixes in 100 |
| | Long silence, or testing a short clip | One detector went from 2% to 98% when 30 s clips were filled up with silence |
| | Uploading a very low-quality MP3 | A badly trained detector flagged nearly every human song. A well-trained one did not |

## Before you release

- Upload the full-quality original, and trim silence at both ends.
- Keep the project file, the raw takes and dated earlier versions.
- Write down every AI tool you used, also for stems, vocals or mastering.

## If your song gets flagged

1. **Check the deadline.** MusicHub, for example, allows 7 days to appeal.
2. **Don't count on a new export.** Inaudible changes seldom change a verdict.
3. **Scan the exact file you uploaded** with [WhyFlagged](https://niallgiblin.github.io/ai-music-detector-study/). It is free, and your song stays on your computer.
4. **Collect evidence of how you made it:** the project file, a screen recording that walks through it, unedited stems, and a phone video of you playing or singing the main parts.
5. **Ask for a review by a person.** WhyFlagged can [write the letter](whyflagged/README.md#write-an-appeal). It only helps together with the evidence.

## What the study can't tell you

- How a distributor's own detector behaves. ACRCloud was tested on 42 human songs only.
- Whether other settings of these tools do worse. Only one to three were tried per tool.
- Whether the letter gets a song accepted. No distributor has seen one.

Details: [amps](README.md), [stems, voice changers and chords](STAGE_B_TOOLCHAIN.md), [mastering and Splice Variations](STAGE_D_PRODUCER_TOOLS.md), [plugins](STAGE_J_PLUGINS.md), [electronic music](STAGE_H_ELECTRONIC.md), [new exports](STAGE_F_INAUDIBLE.md), [ACRCloud](STAGE_K_COMMERCIAL.md).
