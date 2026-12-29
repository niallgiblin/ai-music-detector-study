# Stage G: do the detectors catch newer AI generators?

29 Dec 2026. Rules and predictions were written first: [STAGE_G_PROTOCOL.md](STAGE_G_PROTOCOL.md). 190 AI songs, the same nine open detectors as before, and WhyFlagged 0.3.1.

## Answer

**It depends on the generator, and no detector catches all five.** YuE is caught by almost everything. DiffRhythm and ACE-Step 1.5 get past most detectors, and past WhyFlagged.

Share of songs flagged as AI. YuE and Udio with 120 s of audio, DiffRhythm and ACE-Step 1.5 with 30 s, because their songs are shorter than 120 s:

| | YuE | Udio v1.5 | Udio, 2025 | DiffRhythm | ACE-Step 1.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Songs | 40 | 40 | 40 | 40 | 30 |
| SpecTTTra alpha 120 s | 85% | 2% | 5% | 10% | 3% |
| SpecTTTra gamma 120 s | 95% | 10% | 8% | 12% | 0% |
| SpecTTTra alpha 5 s | 98% | 55% | 38% | 18% | 0% |
| SpecTTTra gamma 5 s | 92% | 20% | 18% | 2% | 3% |
| Fourier, fitted on Suno/Udio | 98% | 88% | 85% | 0% | **60%** |
| Fourier, fitted on a codec | 2% | 0% | 0% | 0% | 20% |
| Cepstral, fitted on a codec | 0% | 0% | 0% | 0% | 0% |
| lofcz Fourier | **100%** | 85% | 78% | 0% | 3% |
| AST 60 s | 65% | **92%** | 82% | **35%** | 0% |
| **WhyFlagged names a decoder** | 90% (as Suno's) | **92%** | 80% | 8% | 0% |
| Flagged by none of the nine | 0 songs | 1 song | 1 song | 21 songs | 9 songs |

With 30 to 40 songs, the 95% intervals reach 15 to 18 points either way. All intervals: [stage_g_generators.csv](results/stage_g_generators.csv).

## What WhyFlagged found

- **YuE looks like Suno to it.** 36 of 40 songs carry the same 200 Hz comb, at the same strength. The tool now says "Suno and YuE" there.
- **Udio v1.5 and 2025 Udio** still leave the 46.875 Hz comb in the difference between left and right.
- **ACE-Step 1.5 leaves a clear comb, and WhyFlagged reads it wrongly.** Its peaks lie every 25 Hz and are strongest at multiples of 250 Hz, which follows from its decoder. All 30 songs got the label "mains hum or converter noise". The text now says that this generator looks the same.
- **DiffRhythm** should have had the 43 Hz comb of a 44.1 kHz decoder, but only 4 of 40 songs show one. These files are MP3s that end near 16.8 kHz. Whether the MP3 step or the decoder explains it was not tested.

No new comb rule was added here. [Stage I](STAGE_I_COMBS.md) tried one for ACE-Step 1.5 and left it out, because it also named too many human songs.

## How the predictions did

| Prediction | Result |
| --- | --- |
| 1. DiffRhythm is named in most songs | **Wrong.** 3 of 40 at 30 s, 4 of 40 with looped audio |
| 2. YuE is not named | **Wrong.** 36 of 40, as Suno's comb |
| 3. The 46.875 Hz comb is in at least 80% of Udio v1.5 songs | **Right.** 37 of 40 |
| 4. ACE-Step 1.5 has a comb, but it is not named | **Right,** though it was called hum, not "unidentified" |
| 5. SpecTTTra misses more than half of every set except Udio v1.5 | **Wrong because of YuE,** where it flags 85-98%. Right for the other three |

## Limits

- **Labels come from others.** YuE and DiffRhythm songs are from ArtifactBench, Udio songs from ai-music-deduplicated. Udio v1.5 was checked by file tag and date. No file anywhere was labelled Udio v2.
- **ACE-Step 1.5 ran here, with 30 prompts from Stage D,** in bfloat16 and without the language model that can rewrite prompts. These are WAV files that never went through a streaming service.
- **ArtifactNet is missing.** Its weights are no longer public.
- Human songs for comparison: open detectors flag 26 of the study's 195, and [24 of 400 others](STAGE_H_ELECTRONIC.md).

```bash
uv run --no-project src/pull_generators.py
data/stage_g/third_party/ACE-Step-1.5/.venv/bin/python src/render_acestep15.py     # 31 min on an M2
.venv/bin/python src/stage_g.py fast && .venv/bin/python src/stage_g.py ast && .venv/bin/python src/stage_g.py summary
```
