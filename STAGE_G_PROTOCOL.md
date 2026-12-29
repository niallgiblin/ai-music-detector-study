# Stage G protocol: newer generators

Written 28 Dec 2026, before any song below was scored. Later changes are dated at the bottom.

## Why

Stage D tested Suno up to v5.5 and ACE-Step 3.5B. Its "modern Udio" turned out to be Udio v1 from 2024. DiffRhythm, YuE, later Udio and ACE-Step 1.5 have not been tested.

## Material

| Set | Songs | Source | How we know what it is |
| --- | ---: | --- | --- |
| `diffrhythm` | 40 | ArtifactBench v1 (from the MoM dataset) | the dataset says so; 95 s, 44.1 kHz, 128 kbps MP3 |
| `yue` | 40 | ArtifactBench v1 (from MoM) | the dataset says so; 48 kHz, 128 kbps MP3 |
| `udio_v1_5` | 40 | ai-music-deduplicated | the file's own tag says "Udio v1.5", created Jul-Dec 2024 |
| `udio_2025` | 40 | ai-music-deduplicated | tag "Udio" without a version, created in 2025 |
| `acestep_1_5` | 30 | made here, 48 kHz WAV, turbo model, the 30 prompts of Stage D | made here |

- **Dataset names are not trusted.** ArtifactBench's `mom_udio` files are called `udio_1_5_*`, but all 40 that were looked at are tagged "Udio v1". They are not used.
- In 2,717 songs of ai-music-deduplicated the tags and dates agree: "Udio v1" up to July 2024, "Udio v1.5" July to December 2024, plain "Udio" from December 2024. No file says v2, so nothing here is called v2.
- Udio songs last at least 120 s, one per account. DiffRhythm songs last 95 s and ACE-Step 1.5 songs 31 s; they are looped for the 120 s detectors, as in Stage D. The 30 s scores are the main result for those two.
- The audio is only scored. ArtifactBench is CC BY-NC.

## Detectors

The same nine, with the Stage D code and formats, and WhyFlagged 0.3.1 without changes. Threshold 0.5, Wilson 95% intervals. Human controls and older generators are those of Stage B and D.

**Left out: ArtifactNet.** Its only published weights (`intrect/artifactnet` on Hugging Face) are no longer public: the repository answers 401 on 28 Dec 2026. They were CC BY-NC with a patent notice. An empty repository of a similar name by someone else is not a substitute.

## Predictions

WhyFlagged looks for combs between 5 and 16 kHz whose spacing is the sample rate divided by a decoder's upsampling steps.

1. **`diffrhythm`: named in most songs.** Its decoder shares the Stable Audio design: 44.1 kHz with a hop of 2048, so combs at 43.07, 86.13 and 172.27 Hz, which WhyFlagged knows as "44.1 kHz power-of-two upsampler".
2. **`yue`: not named.** Its last step is Vocos, which has no upsampling layers, at 44.1 kHz with a hop of 882.
3. **`udio_v1_5` and `udio_2025`: 46.875 Hz in the stereo side channel** in at least 80% of v1.5 songs. For 2025 songs at 192 kbps no number is predicted.
4. **`acestep_1_5`: a comb, but not named.** Its decoder upsamples by 10, 6, 4, 4 and 2 at 48 kHz. That gives 25 and 250 Hz, which WhyFlagged does not know.
5. **SpecTTTra misses more than half of every set except Udio v1.5.**

A decoder grid that is missing from WhyFlagged may be added after this, but only with a new test on songs and human files that played no part in choosing it.

## Changes to this protocol

- **28 Dec 2026, before any song was scored:** `udio_2025` takes songs from all of 2025. The first version started in May, which left 20 songs after keeping one per account.
- **28 Dec 2026, before any song was scored:** the audio is kept in full precision until it is scored. Stage D stored 16 kHz copies in 15-bit steps, which [Stage F](STAGE_F_PROTOCOL.md) found can flip the AST 60 s detector.
- **28 Dec 2026, before any ACE-Step 1.5 song existed:** the model runs in bfloat16 through PyTorch, not in 32 bits through MLX, its default on a Mac. The default needs about 19 GB of memory and this Mac has 16. The weights are published in bfloat16.
