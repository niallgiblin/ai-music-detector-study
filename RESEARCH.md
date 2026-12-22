# Research notes

What was read before and during the study, what it says, and how it changed the design. Compiled 21 Dec 2026.

## How the detectors work

**Fourier fingerprint (Afchar et al., ISMIR 2025).** Generators turn a compressed code back into audio with transposed convolutions.
Each such layer copies the spectrum at regular intervals, which leaves small peaks at fixed frequencies. The positions depend on the
architecture, not on training data or weights. The detector averages the spectrum over time, subtracts its lower envelope, and fits a
logistic regression on what sticks out (5-16 kHz). Reported accuracy is above 99% on several setups. It fell to 40% on one unseen generator (Udio 32).

**SpecTTTra (SONICS, ICLR 2025).** A transformer on mel spectrograms at 16 kHz, so it sees nothing above 8 kHz. Trained on Suno and Udio
against human songs from YouTube. The 120 s models are the strong ones (F1 0.88-0.97, against 0.76-0.78 for 5 s).

## What is known about false positives

| Source | Finding |
| --- | --- |
| Rigaud et al. 2026 (Deezer), arXiv 2607.26874 | One stem passed through EnCodec gets a mix flagged 12-89% of the time (vocals) or 97-100% (accompaniment), depending on level. **This already answers part of question 3 for neural codecs.** |
| Same paper | After HTDemucs separation, real vocals were flagged 94.7% of the time when the *accompaniment* was generated. |
| ArtifactNet, arXiv 2604.16254 | Re-test of the published 120 s SpecTTTra: 27% false positives on its human set. Far above the roughly 1% in the SONICS paper. |
| Lee et al. 2026, arXiv 2612.14491 | Detectors trained on SONICS miss nearly all music from generators they were not trained on. |
| MUSEBENCH, arXiv 2610.20310 | One commercial detector (Resemble AI) flagged 71% of human tracks in their sample. Pitch and tempo changes break the Fourier method (94% missed). |
| Morosanu et al. 2026, arXiv 2608.14916 | Edited human uploads overlap with AI in detector evidence. They do not separate the effect of individual processing steps and name that as future work. |
| Digital Music News, 4 Nov 2026 | All 23 tracks of a human tribute album were rated potentially AI by SubmitHub, as were seven of the 1980s originals. |

**Added 22 Dec 2026, after Stage A was built.** These should have been found first.

| Source | Finding | What it changes |
| --- | --- | --- |
| Dugelay et al. 2026 (Centrale Lyon, Deezer), arXiv 2607.27454, ISMIR 2026 | Log-frequency axis plus cross-correlation makes the Fourier detector immune to speed changes, and recovers the speed factor. Trained on clean songs only: AUC 0.988-0.999 on clean songs, 0.932-0.986 under attack. | Stage A's shift-invariant detector is a replication, not a new method. |
| Namballa et al. 2026, arXiv 2609.26956 | Finds AI *stems* in a mix by weighting a map of synthetic evidence by where the stem dominates. Strong on vocals, drums and guitar, weak on bass. | Stage A's failure to find a coded guitar in a mix is known to need stem-energy information. Plain windows are not enough. |
| Morosanu et al. 2026, arXiv 2608.14916 | A detector trained on AI against *edited human* songs reaches only 0.81 balanced accuracy. | Editing is the hard negative that matters. This is the case for Stage B. |

**The gap.** I found no published test of neural amp captures, and nothing on Splice Variations. News coverage of false positives
names synths, drum machines, sequencers and processed vocals, not amp modelers. That is absence from what I searched, not proof that no one has looked.

## Does NAM have the layer the theory blames?

No. NAM's A2 default config (`nam/train/_resources/config_model_packed.json`, commit 89d9a19) is a WaveNet with 23 dilated convolutions at
audio rate, kernel sizes 6 and 15, LeakyReLU. The NAM source contains no transposed convolution, upsampling or interpolation layer.
HTDemucs has eight transposed convolutions, and EnCodec's decoder is built from them.

So the theory makes two predictions the study can test: NAM should not trigger the Fourier detectors; stem separation might.

**Outcome.** The first held. The second held only in part: HTDemucs does leave peaks on the grid its strides predict (multiples of 44100/256 Hz), but detectors fitted on
other decoders do not flag them. See README, follow-up A.

## Problems found in the materials

1. **SONICS has a format shortcut.** The AI songs sampled here are 16 kHz mono MP3 at about 35 kbps. Human songs are not distributed. A detector fitted on
   these AI songs against ordinary human MP3s can learn the format. Handled by giving every file the same encoding.
2. **SONICS has a length shortcut.** Short songs are mostly AI, and short songs are zero-padded. Measured effect: see README.
3. **EGDB clips average 27 s**, too short for the 120 s models without padding. Handled by joining clips.
4. **EGDB has no formal license.** Its README says "Please feel free to use EGDB". Used locally; no audio is redistributed.

## Constraints on a product

- Deezer's detector code is CC BY-NC 4.0, and its README says the method led to **two patent applications** (December 2024) and is for research only.
  A commercial pre-flight plugin built on the Fourier method needs legal advice first, even with independent code.
- SONICS code and weights are MIT; the SONICS dataset is CC BY-NC 4.0. MUSDB18-HQ is for non-commercial, educational use.
- Deezer says its production detector has layers that are not in the paper, so open-detector results do not transfer to Deezer.

## Sources

- Afchar et al., [A Fourier Explanation of AI-music Artifacts](https://arxiv.org/abs/2506.19108); [code](https://github.com/deezer/ismir25-ai-music-detector)
- Afchar et al., [AI-Generated Music Detection and its Challenges](https://arxiv.org/abs/2501.10111)
- Rahman et al., [SONICS](https://arxiv.org/abs/2408.14080); [code](https://github.com/awsaf49/sonics), [data](https://huggingface.co/datasets/awsaf49/sonics)
- Rigaud et al., [Detection of AI-generated stems within hybrid human-AI music](https://arxiv.org/abs/2607.26874)
- Lee et al., [Modeling What's Fake, Not What's Real](https://arxiv.org/abs/2612.14491)
- [MUSEBENCH](https://arxiv.org/abs/2610.20310) · [ArtifactNet](https://arxiv.org/abs/2604.16254) · [Edited audio as hard negatives](https://arxiv.org/abs/2608.14916)
- [Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler) · [EGDB](https://ss12f32v.github.io/Guitar-Transcription/) · [MUSDB18-HQ](https://zenodo.org/records/3338373) · [FMA](https://github.com/mdeff/fma)
- News: [Digital Music News](https://www.digitalmusicnews.com/2026/11/04/ai-detector-false-positives/) · [RouteNote](https://routenote.com/blog/ai-music-detector-false-positives/) · [iMusician](https://imusician.pro/en/resources/blog/ai-false-positives-in-music)
