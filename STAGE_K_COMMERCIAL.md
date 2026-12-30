# Stage K: a commercial detector on human songs

30 Dec 2026. Rules and predictions were written and committed first: [STAGE_K_PROTOCOL.md](STAGE_K_PROTOCOL.md). The detector is ACRCloud's AI Music Detection, model `20261112-y2iflipq`.

## Answer

**It made no mistake, on a small sample.** It flagged all 20 known AI songs (Suno v5 and v5.5) and none of 42 human songs.
No flag in 42 means that the true false-positive rate can still be anything up to 8.4% (exact 95% interval). That fits the 0.08% that ACRCloud claims, but is far from confirming it.

The two groups are far apart: every AI song got at least 99.35%, and the human songs a median of 1.2% and at most 20.7%. Its limit is 50%.

| Detector | Known AI flagged (20) | Human flagged (42) |
| --- | ---: | ---: |
| **ACRCloud** | **20** | **0** |
| lofcz | 20 | 0 |
| Fourier, fitted on Suno/Udio | 14 | 0 |
| AST 60 s | 10 | 0 |
| Fourier, fitted on a codec | 2 | 0 |
| SpecTTTra gamma 120 s | 1 | 4 |
| SpecTTTra alpha 5 s | 1 | 1 |
| SpecTTTra alpha 120 s | 0 | 1 |
| SpecTTTra gamma 5 s | 0 | 2 |
| Cepstral, fitted on a codec | 0 | 0 |
| At least one of the nine open ones | 20 | 6 |

`WhyFlagged` named a decoder in 18 of the 20 AI songs and in 0 of the 42 human ones.

## What it means

- **One flag from an open detector says little about this commercial one.** The 6 human songs that at least one open detector flagged all got through here.
- **An open detector did as well on these files.** `lofcz` made no mistake either. On other generators it does worse ([Stage D](STAGE_D_PRODUCER_TOOLS.md), [Stage G](STAGE_G_GENERATORS.md)), which was not tested with ACRCloud.
- **There was nothing to explain.** With no flagged human song, the planned `whyflagged explain` runs fell away.

## Limits

- **The free trial ended the test early.** It holds 1 hour of audio for the whole account. The plan had 300 human songs, 300 processed versions and 14 publicly reported cases; a small version had 100 human songs, and 42 of those got through. The order was random, so they are a fair sample of the 100. The user decided on 30 Dec 2026 to leave it there.
- **Not tested:** whether codecs, stem separation or YouTube quality cause flags, whether electronic music is flagged more often (13 electronic songs, none flagged), and the reported cases.
- **It may look better here than in real life.** The songs come from the Free Music Archive, a widely used research collection, and ACRCloud does not say what it trained on.
- The two open 120 s models heard each 59 s clip repeated, which may add to their flags.
- One company's detector, 59 s of each song, and music that was online by March 2017. We don't know which distributors use it.

## How the predictions did

Both held: the gate passed with 20 of 20, and 0 of the human songs were flagged where 0 or 1 of 100 was expected.

## Files

`results/stage_k/small/`: the songs with their licences (`files.csv`), ACRCloud's answers (`acrcloud.csv`) and the open detectors (`fast.csv`, `ast.csv`, on all 120 prepared files). Tests: `results/stage_k_tests_small.csv`. The audio is not in this repository. The files for the full plan are listed in `results/stage_k/files.csv` and can be sent if a higher limit ever becomes available.
