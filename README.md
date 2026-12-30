# Do AI-music detectors flag human guitar played through a neural amp?

A paired test of open AI-music detectors on real guitar playing. The same takes go through a conventional amp simulator and through
Neural Amp Modeler (NAM) captures of that same simulator, so the neural step is the only thing that changes.

> **Make music?** Start with [one page for musicians](FOR_MUSICIANS.md): which tools raise the risk of a false flag, and what to do if your song gets one. Or [scan a song in your browser](https://niallgiblin.github.io/ai-music-detector-study/).

> **Status, 30 Dec 2026: every planned question is answered, through Stage D and the 86 Splice Variation pairs. Stage E explains false flags, and is built into WhyFlagged as `whyflagged explain`. Stages F to H test inaudible changes, newer AI generators and electronic music. Stage I fixes one of WhyFlagged's two comb mistakes in part. Stage J tests four commercial plugins, and Stage K a commercial detector.** What could still be added is in [NEXT_STEPS.md](NEXT_STEPS.md).

## Answers

| Question | Answer |
| --- | --- |
| 1. Is guitar through a neural amp flagged more than through a conventional one? | **No meaningful increase** at normal settings: at most +1.2 points on SpecTTTra (intervals below +4) and +3.3 points on the Suno/Udio Fourier detector at clean only (not significant, Holm p = 0.17), and the same at full quality. One harsher 5 s max-window rule leaves up to +5.3 open at high gain. |
| 2. Are Splice Variations flagged more than their originals? | **Not significantly, on any of nine detectors** (86 pairs). One is a hint: SpecTTTra alpha 5 s flagged 12% of the originals and 24% of the Variations on their own (raw p = 0.035, 0.35 after correction). In a mix almost nothing changed. [Details](STAGE_D_PRODUCER_TOOLS.md#4-splice-variations-question-2) |
| 3. Does a human mix get flagged because it contains such a stem? | **No, across all six detectors at equal loudness** (135 full-length songs, 95% intervals below +4.3 points; five of six below +4.4 even after Bonferroni family-wise adjustment), and five of six at -6 dB (the sixth reaches +6.8 pairwise, +5.3 by medley cluster bootstrap, Holm p = 1.0). A stem through a neural *codec* adds +15 to +21 points at equal loudness. |
| Stretch goal. Can AI-written guitar parts be told from human ones by their notes alone? | **No, once transcribed from audio.** The planned score found nothing. Comparing two models works on the raw MIDI if the detector owns the generator (AUC 0.73), and vanishes after guitar synthesis and Basic Pitch transcription (AUC 0.53, chance). |

These results cover the detectors tested here: nine open ones and, in a small test, ACRCloud's. They say nothing about Deezer's or any distributor's production system.

## The eleven follow-on stages

The study above asks about neural guitar amps. Ten later stages widen it:

| Stage | Question | Short answer |
| --- | --- | --- |
| [A: forensics](STAGE_A_FORENSICS.md) | Can the Fourier detector be fooled, and can it say *why* it flagged something? | **Yes, and only partly.** A 1% speed change defeats it. A regular comb alone does not mean AI, because mains hum and held synth notes leave one too. |
| [B: studio tools](STAGE_B_TOOLCHAIN.md) | Do other tools get human music flagged: LSTM amps, stem separators, voice changers, plain effects? | **Some do.** LSTM amps do not. HTDemucs stems do on one of nine detectors, and a held synth chord on two. Voice conversion was not flagged significantly more, but leaves the clearest mark. |
| [C: WhyFlagged](whyflagged/README.md) | What in *my* file could trip a detector? | A free tool, on the command line or [in the browser](https://niallgiblin.github.io/ai-music-detector-study/). It gives no AI score, and nothing is uploaded. If a song was turned down, it also [writes an appeal](whyflagged/README.md#write-an-appeal) to fill in and send. |
| [D: mastering, tuning & 2025–2026 AI](STAGE_D_PRODUCER_TOOLS.md) | Do automated mastering or vocal pitch correction get human music flagged — and do 2024 detectors still catch Suno v4.5–v5.5, stereo Udio, and ACE-Step 3.5B? | **Mastering: no significant increase**, even when mastered to a Suno v5.5 reference. **Pitch correction: yes, on one of nine detectors** (6.7% of mixes flagged untouched, 11.9% after natural tuning, 14.1% after hard Auto-Tune). **Modern AI:** `SpecTTTra` collapses to `0-18%` on Suno v4.5–v5.5 (still `90-95%` on v3.5 in the same file format), and `lofcz`/`fourier_sonics` miss `93-100%` of local `ACE-Step 3.5B` WAVs — while frozen `WhyFlagged` catches **`100%` of `ACE-Step 3.5B`** (`86.13 Hz`) and **`92-100%` of `48 kHz` Suno v4.5–v5.5** (`200/400 Hz`) zero-shot (and a 28 Dec audit uncovered a `46.875 Hz` comb in Udio's stereo side channel `L - R` on `95-97.5%` of Udio v1/v1.5 tracks). |
| [E: which part did it?](STAGE_E_EXPLAIN.md) | Can we show what in a song pushed a detector over the line? | **Yes for frequency ranges and stems, seldom for a moment in time.** Swapping the blamed parts for ordinary human music lowers the score more than swapping random parts. Now in the tool as `whyflagged explain`. |
| [F: inaudible changes](STAGE_F_INAUDIBLE.md) | Do rounding, dither or 0.1 dB flip a verdict? | **Seldom.** Eight of nine detectors flip at most 1 of 195 human songs. The Fourier detector fitted on Suno/Udio flips 12 and loses 5 of its 6 flags, because of the MP3 step in front of it. |
| [G: newer generators](STAGE_G_GENERATORS.md) | Are YuE, Udio v1.5 and 2025, DiffRhythm and ACE-Step 1.5 caught? | **It depends on the generator.** YuE is caught by almost everything. 21 of 40 DiffRhythm and 9 of 30 ACE-Step 1.5 songs pass all nine detectors. `WhyFlagged` names 92% of Udio v1.5, takes YuE for Suno, and ACE-Step 1.5 for mains hum. |
| [H: electronic music](STAGE_H_ELECTRONIC.md) | Is human electronic music flagged more often? | **No.** 8 of 200 electronic songs against 16 of 200 others. `WhyFlagged` wrongly named a decoder in 4 of the 200, now 3. |
| [I: two comb mistakes](STAGE_I_COMBS.md) | Can `WhyFlagged` stop taking human songs for decoder output, and ACE-Step 1.5 for mains hum? | **The first partly, the second no.** Time-stretching was one cause: wrong decoder labels on stretched human files fell from 57 to 1 of 80. The rule for ACE-Step 1.5 named 72% of unseen songs, but also 10 of 871 human files, over the limit of 1%. It was left out. |
| [J: commercial plugins](STAGE_J_PLUGINS.md) | Do TONEX, Melodyne, Auto-Tune or Ozone 12 get human music flagged? | **TONEX and Ozone: no,** on any of nine detectors. **Gentle Melodyne: no** on the detector where Stage D found the effect; one other is not settled. **Hard Auto-Tune: at most a little.** On that detector, 14 of 134 finished songs against 9 (not settled), and 4 of 292 new raw multitracks against 1 (safe). |
| [K: a commercial detector](STAGE_K_COMMERCIAL.md) | Does ACRCloud's commercial detector flag human songs? | **Not in a small test:** 0 of 42 human songs and all 20 known AI songs. That still allows a false-positive rate of up to 8.4%. The free trial ended the test there. |

```bash
.venv/bin/python -m whyflagged scan song.wav --html report.html
.venv/bin/python -m whyflagged compare dry.wav processed.wav
.venv/bin/python -m whyflagged explain song.wav --stems my_stems/
.venv/bin/python -m whyflagged appeal song.wav
```

## Question 1: solo guitar

240 clips per condition, share flagged as AI at the 0.5 threshold:

| Detector | Emissary (conventional) | NAM copy of the same settings | Real-amp NAM captures | Guitar through a neural codec |
| --- | ---: | ---: | ---: | ---: |
| SpecTTTra alpha, 5 s | 6-7% | 6-8% | 0-3% | 1% |
| SpecTTTra gamma, 5 s | 0-2% | 0-3% | 0% | 0% |
| Fourier, fitted on a codec | 0% | 0% | 0% | **100%** |
| Fourier, fitted on Suno/Udio | 0-3% | 0-7% | 0-2% | 8% |

![Flag rates for solo guitar](figures/flag_rates_clips.png)

- **It matches the theory.** The Fourier method looks for peaks left by upsampling layers. NAM has none, and its output adds none. The small regular comb shared by Dry DI, Emissary and NAM comes from **60 Hz odd AC mains pickup hum** (`120k + 60 Hz`, z = 9.5) and **2 kHz USB interface clock harmonics** (8 and 10 kHz, z = 7.3) already in the EGDB dry recordings; the codec adds tall deconvolution spikes at fixed steps ([plot](figures/fingerprints.png)).
- **High gain moves scores slightly.** Both SpecTTTra models score the high-gain NAM copy a little more "AI" than the original. The shift is consistent but
  small: for the alpha model the median score goes from 0.07 to 0.11, far from the 0.5 line.
- **Scoring by the most suspicious 5 s window is less kind.** With this "max" rule the alpha model flags 36% of high-gain clips through the
  conventional amp and 42% through NAM (+6.2 points, 95% interval +2.9 to +9.6, Holm p = 0.001). That variant failed the quality gate because it also flags
  15.8% of ordinary human songs, so it is reported but not used. The gamma version passed the gate and gives +2.5 points (0.0 to +5.3), just over the 5-point limit.

**What this does not show.** The SpecTTTra models hardly react to guitar through a neural codec either. For them, "NAM is not flagged" says little about NAM:
they may simply not recognise neural processing on solo guitar. Follow-up C points the same way.

## Question 3: full mixes

Guitar mixed with the real drums, bass and vocals of **135 full-length (>=140 s) MUSDB18-HQ songs** (49 test + 86 train, excluding short excerpts that would zero-pad the backing), at equal loudness and 6 dB lower ([PROTOCOL.md](PROTOCOL.md) has the details).

| Detector | Mix with conventional amp | Mix with NAM copy | Largest plausible increase (0 LU / -6 LU) | Mix with codec guitar (0 LU) |
| --- | ---: | ---: | ---: | ---: |
| SpecTTTra alpha, 120 s | 0% | 0% | +2.8 / +2.8 points | 0% |
| SpecTTTra gamma, 120 s | 0-3% | 0-2% | +4.3 / +3.0 | 2% |
| SpecTTTra alpha, 5 s | 1-2% | 1-2% | +3.1 / +3.1 | 1% |
| SpecTTTra gamma, 5 s | 0% | 0% | +2.8 / +2.8 | 0% |
| Fourier, fitted on a codec | 0% | 0% | +2.8 / +2.8 | 21% |
| Fourier, fitted on Suno/Udio (1-7 kHz) | 3-9% | 3-7% | **+2.7** / +6.8 (+5.3 cluster) | 24% |

- **At equal loudness (`0 LU`), all six detectors rule out a +5-point increase** (pairwise 95% upper bounds +2.7 to +4.3 points; five of six stay <= +4.4 even under simultaneous Bonferroni family-wise intervals across the three tones).
- **At `-6 LU`, five of six stay below +3.1 points**, while the Suno/Udio Fourier detector reaches +2.2 points at high gain (95% Newcombe interval -1.8 to +6.8; medley cluster bootstrap -0.8 to +5.3, Holm p = 1.00; below +3 points at the 95%-recall threshold).
- **Removing LAME's ~7.26 kHz MP3 low-pass cliff fixed the Suno/Udio Fourier detector.** Earlier 1-8 kHz fits flagged up to 25% of conventional mixes because LAME's brickwall cutoff at ~7.26 kHz produced an artificial envelope-edge spike. Restricting the band to `1-7 kHz` with a physical ~27 Hz envelope window cut conventional-mix false flags to 3-9%, cut MUSDB human control false flags from 14.3% to 2.0%, and raised 30 s AI recall from 90.0% to 99.3%. The few NAM mixes it still flags show none of the regular peaks that real AI songs have ([plot](figures/fingerprints_flagged.png)).
- **One codec stem can get a human mix flagged**, adding +15 to +21 points at equal loudness on the Fourier detectors.

![Flag rates for mixes](figures/flag_rates_mixes_146.png)

## Does the answer hold for a full-quality upload?

Yes. The tests above first encode everything as a 16 kHz, 35 kbps MP3, the format of the SONICS AI songs. That step could hide an effect, so I scored the SpecTTTra
models again on the same clips and mixes without it.

| Material | Largest NAM increase | Largest upper bound (pairwise / Bonferroni) |
| --- | ---: | ---: |
| Solo clips (240) | +0.4 points | +2.4 / +3.1 |
| Mixes (135 full-length songs, both levels) | +0.7 | +4.3 / +5.6 |

These cover every SpecTTTra variant that passed the quality gate, at both thresholds. Overall false flags are higher at full quality: the alpha 5 s model flags 13-15% of clips
through the conventional amp instead of 6-8%, and 22% of dry guitar. The neural step does not add to that. The real-amp captures were flagged *less* than Emissary.

## What did cause false flags

These are larger than anything the neural amp did.

| Cause | Detector | Human music flagged |
| --- | --- | --- |
| Song cut to 30 s and padded with silence, as the official SONICS demo does | SpecTTTra alpha 120 s | 2% → **98%** (57 songs) |
| | SpecTTTra gamma 120 s | 5% → **68%** |
| 16 kHz, 35 kbps MP3 encoding (when scored over 1-8 kHz across LAME's ~7.26 kHz cutoff cliff) | Fourier detector fitted over 1-8 kHz without matching formats | 0% → **97-100%** (169 songs); drops to **1-3%** once restricted inside the 1-7 kHz passband |
| Scoring a bare stem instead of the song, at full quality | SpecTTTra alpha 120 s | true human vocals **39%**, drums and bass 22%, all three together 12% (49 songs) |

The MP3 row is a trap for anyone training on SONICS. Its AI songs ship as low-bitrate 16 kHz MP3s with a brickwall LAME low-pass cliff at ~7.26 kHz. Fitted over `1-8 kHz` against ordinary human MP3s, a detector learns that 7.26 kHz cutoff cliff and flags 97-100% of low-bitrate human MP3s; restricting the band strictly inside the shared `1-7 kHz` passband eliminates the shortcut (1-3% human false flags, 99-100% AI recall).

The published SpecTTTra models do not have that problem. For them the MP3 step *lowers* false flags on full-quality mixes (gamma 120 s: 22% → 6%).

## Follow-ups

A to C are exploratory, added after the main design. D is the plan's stretch goal, cut down to MIDI.

### A. NAM leaves no decoder peaks. Stem separation does

> **Update from [Stage B](STAGE_B_TOOLCHAIN.md):** a detector added later, a 60 s transformer, does flag some HTDemucs stems: 14-18% of backing tracks, against 0% of real ones. "None of the detectors" below means the six of this study.

![Peaks added by each process](figures/peaks_added.png)

HTDemucs has the upsampling layers the theory blames, and it leaves peaks exactly where its strides predict. Yet none of the detectors flagged separated stems
significantly more often than the true human stems (49-50 songs, so effects up to about 17 points stay possible). They were fitted on other decoders and do not know its pattern.

I then fitted a Fourier detector for each job, cross-validated so that no clip or song is in both fit and test:

| Can a purpose-built detector tell apart... | Pairs ranked correctly (50% = chance) |
| --- | ---: |
| guitar through EnCodec and the clean guitar | 100% |
| vocals separated by HTDemucs and the true vocals | 98% |
| a NAM copy and its amp, same capture as in the fit | 92% clean, 98% crunch, 56% high gain |
| a NAM copy and its amp, **different** capture from the fit | 41-55% |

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
| SpecTTTra alpha, 5 s | 15% | 3% | **0%** |
| SpecTTTra gamma, 5 s | 3% | 0% | **0%** |
| Fourier, fitted on EnCodec | 0% | 73% | 78% |
| Fourier, fitted on Suno/Udio (1-7 kHz) | 5% | 43% | 28% |

The Fourier detectors react about as strongly to human guitar that only passed through the codec, so they detect the decoder, not who composed the part.
I guessed that Splice Variations would be flagged for the same reason. They were not, at least not significantly: on their own, the two Fourier detectors flagged none of them ([86 pairs](STAGE_D_PRODUCER_TOOLS.md#4-splice-variations-question-2)).

### D. AI-written guitar parts barely stand out once played and transcribed

The Anticipatory Music Transformer (small) continued the first 5 s of real guitar parts from Lakh MIDI for 15 s. Each AI part is compared with what the human wrote after the
same opening. "Distinctive" parts are those built from less common patterns, with the cut-off fixed in advance. AUC is the chance that an AI part scores higher than a human one: 0.5 is guessing, 1 is perfect.

![Separation of AI and human guitar parts](figures/composition.png)

- **The planned score found nothing:** how predictable a part looks to a model does not separate AI from human parts (AUC 0.49 and 0.43 on distinctive parts).
  The score does react to music, since all 120 human parts beat their pitch-shuffled copies.
- **Comparing two models does work, on the written notes.** Parts look more natural to the model that wrote them than to a second model. I found this after seeing the data, so I fixed the test
  and ran it on 120 new pairs: AUC 0.73 (0.65 to 0.81). That is still weak in use: with 10% of human parts flagged, it catches 17% of the AI ones. It also needs the generator itself.
- **Playing and transcribing removes it.** With simulated loose timing it drops to 0.64, with simulated i.i.d. transcription errors to 0.56 (0.47 to 0.65), and when synthesized as plucked-string guitar audio through the 4x12 cab IR and transcribed with Spotify's **Basic Pitch** model it falls to **0.53** (0.44 to 0.62; 11% caught at 10% human false flags), which is pure chance.
- **Without the generator the faint pitch trace also vanishes after real transcription** (AUC 0.61 as written, 0.53 after Basic Pitch).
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

Put before and after files with matching names in two folders (the second may add `_variation`, `_var` or `_ai`):

```bash
.venv/bin/python src/pairs.py path/to/before path/to/after --out-prefix my_test
```

[src/pairs.py](src/pairs.py) scores all **nine open study detectors** plus **`WhyFlagged`** physical comb and cutoff diagnostics, both **solo** (looping clips `< 5 s` without zero-padding) and **`-6 LU` inside 30 s human MUSDB mixes**, writing `results/scores_my_test.csv` and `results/summary_my_test.csv`. Both files of a pair are cut to the shorter length. About 30 pairs will show a large effect; ruling out a `< +5`-point effect takes at least 75.

## Licence

- **Code** (`src/`, `tests/`, `whyflagged/` and `web/`): [MIT](LICENSE).
- **Texts, figures and results:** [CC BY 4.0](LICENSE-CC-BY-4.0.md). You may reuse them if you give credit.
- **Exceptions:** the twelve songs in `whyflagged/assets/music` keep [their own licences](whyflagged/assets/music/CREDITS.md), and the fitted models in `results/models/` are for non-commercial use only.

## Reproduce

```bash
uv sync --python cpython-3.11-macos-aarch64   # Apple Silicon; on Linux: uv sync. Needs ffmpeg
.venv/bin/python src/download.py egdb         # then: sonics, fma, musdb, musdb_train, guitarset
```

`run_rest.sh`, `run_test.sh`, `run_night.sh`, `run_ext.sh`, `run_raw.sh` and `run_composition.sh` hold the exact order of the render, scoring and follow-up steps.
The composition test needs the Lakh MIDI files; set their folder at the top of `src/night_composition.py`.
`src/analyse.py` and `src/figures.py` rebuild the tables and plots from `results/` and the stored fingerprints in `data/fp/`.

Stages A and B list their own commands at the end of their documents. `.venv/bin/python -m pytest tests` checks WhyFlagged; Node is needed to compare it with the browser version.

Rendering Emissary needs the plugin and an Intel Python (`.venv-x86`) on Apple Silicon. NAM renders use the `render` tool from NeuralAmpModelerCore.
No audio is included: EGDB has no formal licence, and MUSDB18-HQ and SONICS are non-commercial.
