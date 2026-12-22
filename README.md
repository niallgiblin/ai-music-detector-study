# Do AI-music detectors flag human guitar played through a neural amp?

A paired test of open AI-music detectors on real guitar playing. The same takes go through a conventional amp simulator and through
Neural Amp Modeler (NAM) captures of that same simulator, so the neural step is the only thing that changes.

> **Status, 22 Dec 2026: complete, except question 2 (Splice Variations), which needs a Splice subscription.**

## Answers

| Question | Answer |
| --- | --- |
| 1. Is guitar through a neural amp flagged more than through a conventional one? | **No meaningful increase** at normal settings: at most +1.2 points, with intervals below +4, and the same at full quality. One harsher scoring variant leaves up to +5.3 open at high gain. |
| 2. Are Splice Variations flagged more than their originals? | **Not tested.** Needs a Splice subscription. The scorer is ready (see below). |
| 3. Does a human mix get flagged because it contains such a stem? | **No, for four of five detectors** (146 songs, increase below +3 points). The fifth is too noisy on mixes to say. A stem that went through a neural *codec* is different: up to +25 points. |
| Stretch goal. Can AI-written guitar parts be told from human ones by their notes alone? | **Barely.** The planned score found nothing. A better one works on the written notes if the detector has the generator itself (AUC 0.73), and mostly fades once playing and transcription are simulated. |

These results cover the detectors tested here. They say nothing about Deezer's or any distributor's production system.

## Question 1: solo guitar

240 clips per condition, share flagged as AI at the 0.5 threshold:

| Detector | Emissary (conventional) | NAM copy of the same settings | Real-amp NAM captures | Guitar through a neural codec |
| --- | ---: | ---: | ---: | ---: |
| SpecTTTra alpha, 5 s | 6-8% | 6-8% | 0-3% | 1% |
| SpecTTTra gamma, 5 s | 0-3% | 0-3% | 0% | 0% |
| Fourier, fitted on a codec | 0% | 0% | 0% | **100%** |
| Fourier, fitted on Suno/Udio | 0-1% | 1-2% | 1-3% | 10% |

![Flag rates for solo guitar](figures/flag_rates_clips.png)

- **It matches the theory.** The Fourier method looks for peaks left by upsampling layers. NAM has none, and its output shows none. The codec adds tall peaks
  at fixed steps ([plot](figures/fingerprints.png)).
- **High gain moves scores slightly.** Both SpecTTTra models score the high-gain NAM copy a little more "AI" than the original. The shift is consistent but
  small: for the alpha model the median score goes from 0.07 to 0.11, far from the 0.5 line.
- **Scoring by the most suspicious 5 s window is less kind.** With this "max" rule the alpha model flags 36% of high-gain clips through the
  conventional amp and 42% through NAM (+5.8 points, 95% interval +2.5 to +9.1, p = 0.002). That variant failed the quality gate because it also flags
  17.5% of ordinary human songs, so it is reported but not used. The gamma version passed the gate and gives +2.5 points (0.0 to +5.3), just over the 5-point limit.

**What this does not show.** The SpecTTTra models hardly react to guitar through a neural codec either. For them, "NAM is not flagged" says little about NAM:
they may simply not recognise neural processing on solo guitar. Follow-up C points the same way.

## Question 3: full mixes

Guitar mixed with the real drums, bass and vocals of 146 MUSDB18-HQ songs, at equal loudness and 6 dB lower. The first 50 songs could not settle the question,
so 96 more were added after seeing them ([PROTOCOL.md](PROTOCOL.md) has the details).

| Detector | Mix with conventional amp | Mix with NAM copy | Largest plausible increase | Mix with codec guitar |
| --- | ---: | ---: | ---: | ---: |
| SpecTTTra alpha, 120 s | 0% | 0% | +2.6 points | 0% |
| SpecTTTra gamma, 120 s | 0-3% | 0-3% | +2.7 | 0-2% |
| SpecTTTra alpha, 5 s | 1% | 1% | +2.9 | 1% |
| Fourier, fitted on a codec | 0% | 0% | +2.6 | 12-16% |
| Fourier, fitted on Suno/Udio | 9-25% | 7-31% | **+13.5** | 30-38% |

- **Four of the five detectors show no effect** by the rule set in advance (interval below +5 points).
- **The fifth stays open.** It leans +5.5 points at high gain (-2.6 to +13.5, not significant). The lean was +10 in the first 50 songs and +3 in the 96 new ones,
  which is what a chance result does. At the stricter threshold that catches 95% of AI songs, its interval stays below +4 points.
- **That detector is also the least reliable here.** It flags up to 25% of mixes with the *conventional* amp. The NAM mixes it flags show none of the regular
  peaks that real AI songs have ([plot](figures/fingerprints_flagged.png)).
- **Real-amp captures** give the same picture. The largest lean is the Hiwatt on that fifth detector (+9 points, not significant after correction, and its tone differs from Emissary's).
- **One codec stem can get a human mix flagged**, but only by the Fourier detectors.

![Flag rates for mixes](figures/flag_rates_mixes_146.png)

## Does the answer hold for a full-quality upload?

Yes. The tests above first encode everything as a 16 kHz, 35 kbps MP3, the format of the SONICS AI songs. That step could hide an effect, so I scored the SpecTTTra
models again on the same clips and mixes without it.

| Material | Largest NAM increase | Largest upper bound |
| --- | ---: | ---: |
| Solo clips (240) | +0.4 points | +2.4 |
| Mixes (146 songs, both levels) | +0.7 | +4.0 |

These cover every SpecTTTra variant that passed the quality gate, at both thresholds. Overall false flags are higher at full quality: the alpha 5 s model flags 13-15% of clips
through the conventional amp instead of 6-8%, and 22% of dry guitar. The neural step does not add to that. The real-amp captures were flagged *less* than Emissary.

## What did cause false flags

These are larger than anything the neural amp did.

| Cause | Detector | Human music flagged |
| --- | --- | --- |
| Song cut to 30 s and padded with silence, as the official SONICS demo does | SpecTTTra alpha 120 s | 2% → **98%** (57 songs) |
| | SpecTTTra gamma 120 s | 5% → **68%** |
| 16 kHz, 35 kbps MP3 encoding | Fourier detector fitted without matching formats | 0% → **97-100%** (169 songs) |
| Scoring a bare stem instead of the song, at full quality | SpecTTTra alpha 120 s | true human vocals **39%**, drums and bass 24%, all three together 14% (49-50 songs) |

The MP3 row is a trap for anyone training on SONICS. Its AI songs ship as low-bitrate 16 kHz MP3s. Fitted against ordinary human MP3s, my detector separated
the two perfectly, and had learned the file format. Once every file gets the same encoding, it works on content but flags 6-14% of human songs.

The published SpecTTTra models do not have that problem. For them the MP3 step *lowers* false flags on full-quality mixes (gamma 120 s: 22% → 6%).

## Follow-ups

A to C are exploratory, added after the main design. D is the plan's stretch goal, cut down to MIDI.

### A. NAM leaves no decoder peaks. Stem separation does, but nothing flags it yet

![Peaks added by each process](figures/peaks_added.png)

HTDemucs has the upsampling layers the theory blames, and it leaves peaks exactly where its strides predict. Yet none of the detectors flagged separated stems
significantly more often than the true human stems (49-50 songs, so effects up to about 17 points stay possible). They were fitted on other decoders and do not know its pattern.

I then fitted a Fourier detector for each job, cross-validated so that no clip or song is in both fit and test:

| Can a purpose-built detector tell apart... | Pairs ranked correctly (50% = chance) |
| --- | ---: |
| guitar through EnCodec and the clean guitar | 100% |
| vocals separated by HTDemucs and the true vocals | 98% |
| a NAM copy and its amp, same capture as in the fit | 96% clean, 98% crunch, 57% high gain |
| a NAM copy and its amp, **different** capture from the fit | 41-52% |

So one NAM capture can be told from its amp if a detector is trained on that very capture, from faint differences above 5 kHz. Nothing carries over to the
next capture, so I found no general "NAM signature". Stem separation is the bigger risk: a detector trained on HTDemucs output would very likely flag it.

### B. Silence gets short songs flagged; looping avoids it

![Padding against looping](figures/length.png)

The 120 s SpecTTTra models need 120 s of audio. When 60 s or less is real music and the rest is silence, half or more of the human
songs get flagged. Looping the music instead keeps false flags at 1-5% and still catches 88-100% of AI songs.

### C. The published SONICS models miss AI guitar from another generator

MusicGen-small heard 8 s of a human guitar clip and continued it for 20 s (40 clips):

| Detector | True human continuation | Same audio through MusicGen's codec | AI-generated continuation |
| --- | ---: | ---: | ---: |
| SpecTTTra alpha, 5 s | 18% | 3% | **0%** |
| SpecTTTra gamma, 5 s | 3% | 0% | **0%** |
| Fourier, fitted on EnCodec | 0% | 68% | 70% |
| Fourier, fitted on Suno/Udio | 0% | 70% | 83% |

The Fourier detectors react about as strongly to human guitar that only passed through the codec, so they detect the decoder, not who composed the part.
If Splice Variations are made with a similar decoder, they would probably be flagged. That is a guess until real pairs are scored.

### D. AI-written guitar parts barely stand out once played and transcribed

The Anticipatory Music Transformer (small) continued the first 5 s of real guitar parts from Lakh MIDI for 15 s. Each AI part is compared with what the human wrote after the
same opening. "Distinctive" parts are those built from less common patterns, with the cut-off fixed in advance. AUC is the chance that an AI part scores higher than a human one: 0.5 is guessing, 1 is perfect.

![Separation of AI and human guitar parts](figures/composition.png)

- **The planned score found nothing:** how predictable a part looks to a model does not separate AI from human parts (AUC 0.49 and 0.43 on distinctive parts).
  The score does react to music, since all 120 human parts beat their pitch-shuffled copies.
- **Comparing two models does work, on the written notes.** Parts look more natural to the model that wrote them than to a second model. I found this after seeing the data, so I fixed the test
  and ran it on 120 new pairs: AUC 0.73 (0.65 to 0.81). That is still weak in use: with 10% of human parts flagged, it catches 17% of the AI ones. It also needs the generator itself.
- **Playing and transcribing mostly removes it.** With simulated loose timing it drops to 0.63, and with simulated transcription errors to 0.56 (0.47 to 0.64), which is no longer a demonstrated signal.
- **Without the generator there is a faint trace** in the pitches (AUC 0.57-0.61). It is too weak to use.
- **The plan's suspicion was partly right.** On human parts, predictability does track how common the material is (rank correlation 0.2-0.35).
  But leaving out common material is not what hides the AI parts: the planned score finds nothing in common material either.

The first run of this test had two faults of mine and was thrown out. [COMPOSITION_PROTOCOL.md](COMPOSITION_PROTOCOL.md) records them, the re-run and the confirmation rules.

## Method in brief

- **Guitar:** 240 dry recordings from EGDB, rendered through Ignite Emissary at clean, crunch and high-gain settings.
- **Matched NAM copies:** one NAM A2 capture trained per setting. Their error on real guitar is 0.15-0.8% (median per setting), so tone is not a factor.
- **Real-amp captures:** a Twin Reverb, a Hiwatt DR103 and an Orange TH30. Secondary, because their tone differs from Emissary's.
- **Known positive:** the same guitar through EnCodec, to show whether a detector can react to neural processing on guitar at all.
- **Quality gate:** a detector counts only if it flags at least 80% of AI songs and at most 10% of human songs.
- **Test:** exact McNemar on pairs, Holm-corrected. "No effect" is claimed only if the 95% interval for the increase stays below +5 points.

The rules were written before any guitar condition was scored. Every later change is dated in [PROTOCOL.md](PROTOCOL.md).
Background and sources are in [RESEARCH.md](RESEARCH.md).

## Limits

- **Two detector families.** Fourier (my own fit of the published method) and the published SpecTTTra weights. No commercial detector was tested.
- **One conventional amp simulator**, one cabinet and one guitar dataset.
- **NAM A2 only.** ToneX was not tested.
- **AI controls are Suno v3/v3.5 and Udio** from SONICS. Newer generators may behave differently.
- **The 5 s SpecTTTra models are the weaker published ones.** The strong 120 s models need long audio, so clips were joined into 47 medleys. That is too few to rule out a 5-point effect.
- **The composition test covers one generator**, guitar only. Playing and transcription were simulated with error levels I assumed.

## Test your own files

Put matching file names in two folders, for example Splice originals and their Variations:

```bash
.venv/bin/python src/pairs.py data/splice/original data/splice/variation
```

It prints flag rates, the paired difference and intervals. Files under 5 s are looped. About 30 pairs will show a large effect. Ruling out a 5-point one takes at least 75, and more if any get flagged.

## Reproduce

```bash
uv sync --python cpython-3.11-macos-aarch64   # Apple Silicon; on Linux: uv sync. Needs ffmpeg
.venv/bin/python src/download.py egdb         # then: sonics, fma, musdb, musdb_train
```

`run_rest.sh`, `run_test.sh`, `run_night.sh`, `run_ext.sh`, `run_raw.sh` and `run_composition.sh` hold the exact order of the render, scoring and follow-up steps.
The composition test needs the Lakh MIDI files; set their folder at the top of `src/night_composition.py`.
`src/analyse.py` and `src/figures.py` rebuild the tables and plots from `results/` and the stored fingerprints in `data/fp/`.

Rendering Emissary needs the plugin and an Intel Python (`.venv-x86`) on Apple Silicon. NAM renders use the `render` tool from NeuralAmpModelerCore.
No audio is included: EGDB has no formal licence, and MUSDB18-HQ and SONICS are non-commercial.
