# Stage B: which studio tools get human music flagged?

Every item here is human music with one step changed: an amp capture, a stem separator, a voice changer, or an ordinary effect. Each is compared with the same music without that step.
The question, sets, detectors and five predictions were [written down first](STAGE_B_PROTOCOL.md). Changes made along the way are listed at the end of that file.

## Answers

| Tool | Do open detectors flag it more? | Does it leave a trace? |
| --- | --- | --- |
| LSTM amp captures (the GuitarML / AIDA-X type) | **No meaningful increase** on eight detectors, on solo guitar or in a mix: every upper bound is below +5 points. The ninth saw fewer clips and flagged none. (The two 120 s models only scored the mixes) | No comb |
| Stem separation, HTDemucs | **Yes, on one of nine detectors:** the 60 s transformer flags 18% of separated backing tracks and 0% of the real ones | Yes, a comb |
| Stem separation, Mel-Band RoFormer | **No significant increase**, but 49 songs leave up to +18 points open | No comb. A detector fitted on it is right on 74% of vocal pairs |
| Vocoder alone, BigVGAN | **No significant increase**, up to +11 points open | Yes, a comb |
| AI voice conversion, Seed-VC | **No significant increase**, but up to +25 points open on the bare vocal | **Yes, the strongest.** Visible in half of the full mixes |
| 12-bit sampler, hard clipping, channel vocoder | **No significant increase.** The channel vocoder leaves up to +17 points open | No decoder comb |
| A held synth chord | **Yes**, on two of nine detectors | A comb of its own |

**In short:** LSTM amps did not raise flags. HTDemucs stems did, on one detector. No detector flagged voice conversion significantly more often, but it leaves the clearest mark, so one trained on it would find it easily.

![Change in flag rate for each tool and detector](figures/stage_b_matrix.png)

All detectors passed the quality gate at both lengths ([table](results/stage_b_gate.csv)). Full results: [tests](results/stage_b_tests.csv), [rates](results/stage_b_rates.csv).

## Separated stems do get flagged, by one detector

The 60 s transformer (`ast60`) flagged 9 of 49 HTDemucs backing tracks and none of the real ones. One hit among 156 tests can be luck, so I repeated it. I decided beforehand that only the new songs would count as confirmation.

| Audio | Songs | HTDemucs backing | HTDemucs vocals | Real stems |
| --- | --- | --- | --- | --- |
| First test: 30 s, looped to 60 s | 49 | 18% | 4% | 0% |
| **New songs, same steps** | 86 | **14%** (p = 0.0005) | 8% (p = 0.016) | 0% |
| First songs again, 60 s without a loop | 49 | 4% (not significant) | 4% (not significant) | 0% |

- **It is confirmed for short excerpts.** On longer audio it is weaker, and 49 songs are too few to say whether it is there at all.
- **RoFormer stems were not flagged** by this detector (0 of 49 vocals and backing tracks).
- **These are bare stems, not songs.** I did not test this detector on a full mix with one separated stem in it.
- HTDemucs learned from the new songs, so its stems there may be cleaner than usual.

([Table](results/stage_b/check_separator_ast.csv), [script](src/check_separator_ast.py).) The other eight detectors showed no significant increase for either separator.

## Voice conversion leaves a clear mark that nobody checks for

![Average change in the highs for four tools](figures/stage_b_traces.png)

HTDemucs, BigVGAN and Seed-VC all leave peaks at multiples of 86.13 Hz, which is 44,100 / 512. RoFormer has no upsampling layers and leaves none.

| Vocal | WhyFlagged finds the comb: vocal alone | In the full mix |
| --- | --- | --- |
| Original singer | 0% | 0% |
| Through BigVGAN | 51% | 0% |
| Through Seed-VC, to another singer | 98% | 51% |

**Seed-VC shows more than its vocoder alone** because it also makes the highs louder: 5 dB more than the original singer at 8-12 kHz, 11 dB more at 12-16 kHz. That lifts the comb above the band.
**Part of that is my shortcut.** I ran Seed-VC at 10 diffusion steps to save time, and people often use 30 or more. On nine songs rendered again at 30 steps, the highs were still too loud, but less so, and WhyFlagged
found the comb in 9 of 9 vocals and 4 of 9 mixes, against 9 and 5 at 10 steps ([table](results/stage_b/check_seedvc_steps.csv)). Expect somewhat fewer hits in mixes than the table shows.

A detector fitted on one of these tools ranks the processed version higher in this share of pairs ([table](results/stage_b_purpose_built.csv)):

| Tool | Vocal | In the mix, or backing |
| --- | --- | --- |
| BigVGAN | 99% | 79% (mix) |
| Seed-VC | 99% | 99% (mix) |
| HTDemucs | 94% | 86% (backing) |
| RoFormer | 74% (62-86%) | 70% (backing) |

The Seed-VC figure mixes two things, the decoder and the change of singer. BigVGAN alone isolates the decoder.

**One hint to follow up:** SpecTTTra alpha 120 s flagged 22% of bare Seed-VC vocals against 10% of the originals. With 49 songs that is not significant (Holm p = 0.28).

## LSTM amps behave like NAM

- **Same answer as for NAM:** no increase on 240 solo clips in three tones, on 135 full mixes, or on 60 solos over a matching rhythm part. The last set is small and leaves up to +9 points open.
  The 60 s transformer scored a quarter of the clips and half of the mixes, and flagged none of either.
- **No general signature.** A detector fitted on one tone's copy is right on 77% (clean), 75% (crunch) and 53% (high gain) of pairs. Moved to another tone's copy it drops to 50-58%, close to chance.
  It learns that capture's small tone difference, not "LSTM".
- **The copies are close, but the high-gain one is the weakest.** Median error against the real amp plugin: 0.01% clean, 0.09% crunch, 1.3% high gain (worst clip 8.6%).

## Held notes are the real false alarm

One sawtooth chord held through the song, 9 LU below the mix, got **67% of human songs flagged by the shift-invariant detector** from Stage A and 12% by the Suno/Udio Fourier detector (4% without it).

That was one chord, so I tried new random ones on the 49 test songs, at three levels. This check was added after seeing the result:

![Human songs flagged with a held chord at three levels](figures/stage_b_held_notes.png)

- **20-29% of songs were still flagged by the shift-invariant detector**, even with the chord 21 LU down. A regular comb is what it looks for, and a held note is one.
- The published `lofcz` detector and the codec-fitted Fourier detector were never fooled.
- **The Stage A comb attribution was fooled too:** it called the fixed chord a "44.1 kHz upsampler" in 106 of 135 songs. [WhyFlagged](whyflagged/README.md) has a stricter rule: 0 of 120 other songs with new chords.

## How the predictions did

| Prediction | Result |
| --- | --- |
| 1. LSTM amps cause no increase | **Held** |
| 2. RoFormer leaves no grid peaks, a fitted detector ranks at least 80% of pairs correctly, and existing detectors flag neither separator | **One of three.** No peaks, but only 74% on vocals and 70% on backing, and `ast60` flags HTDemucs |
| 3. BigVGAN and Seed-VC leave the 86.13 Hz family, detectors react more to the bare vocal than to the mix, and the vocoder explains all of it | **Partly.** The peaks are there, but no detector flagged either significantly more, so the comparison with the mix says nothing. Seed-VC leaves a much stronger mark than BigVGAN alone |
| 4. No ordinary effect raises flags, and a held chord is not mistaken for a decoder | **Wrong about the chord**, on both counts. Right about the other three |
| 5. `lofcz` reads the MP3 format, so at least half of human songs get flagged after a 16 kHz MP3 step | **Wrong.** 1-2% were flagged |

## Limits

- **Small sets for separation and voices.** 49 songs of 30 s can exclude a large effect, not a 5-point one.
- **One model per type.** Other voice changers, separators and amp-capture formats may differ. Commercial ones were not tested.
- **Open detectors only.** This says nothing about Deezer's or any distributor's system.
- **The positives are Suno v3/v3.5 and Udio.** Newer generators may differ.
- **The held chord is a worst case:** it lasts the whole song. Shorter held notes were not tested.
- **Not tested:** ToneX, Splice Variations, pitch correction, neural mastering.

## Reproduce

```bash
.venv/bin/python src/download.py guitarset
git clone https://github.com/Plachtaa/seed-vc data/stage_b/third_party/seed-vc && git -C data/stage_b/third_party/seed-vc checkout 51383ef      # needs .venv-b, see below
.venv/bin/python src/stage_b_material.py voice                 # cuts the 30 s with most singing
./run_stage_b_gpu.sh                                           # LSTM training, voices, RoFormer: about 3 h on an Apple GPU
for t in clean crunch high; do .venv/bin/python src/stage_b_material.py lstm $t; done
.venv-x86/bin/python src/render_guitarset.py; .venv/bin/python src/render_gset_captures.py nam; .venv/bin/python src/render_gset_captures.py lstm
.venv/bin/python src/stage_b_score.py cpu controls120 controls30 lstm lstm_mix dsp gset      # then the same with spec
AST_EVERY=2 .venv/bin/python src/stage_b_score.py ast controls120 controls30
./run_stage_b_score.sh                                         # sep and voice, the 60 s transformer, tables, figures
.venv/bin/python src/check_lstm_twins.py; .venv/bin/python src/check_held_notes.py; .venv/bin/python src/check_separator_ast.py
.venv-b/bin/python src/render_voice.py seedvc 99 30 --check && .venv/bin/python src/check_seedvc_steps.py
```

Seed-VC and BigVGAN run in their own environment, `.venv-b` (PyTorch 2.11, transformers 4.46.3). Seed-VC is GPL-3.0: it is only used to render test audio, and none of its code is in this repository.
