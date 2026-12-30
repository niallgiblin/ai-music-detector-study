# Stage J protocol: commercial plugins, and songs a distributor rejected

Written 29 Dec 2026, before any plugin was installed and before any of this audio was rendered or scored. Later changes are dated at the bottom with their reason.

## Questions

1. **TONEX:** is human guitar through a TONEX capture flagged more often than the same take through the amp it copies?
2. **Melodyne and Auto-Tune:** does tuning a human vocal get the song flagged more often? Stage D found this with an open tool, on one detector.
3. **Ozone:** does mastering with Ozone 12 get a human song flagged more often, above all with the modules that use machine learning?
4. **Rejected songs:** what do the open detectors and WhyFlagged say about human songs that a distributor really rejected as AI?

## Audio

`src/stage_j.py prepare` made the input files. They are in `data/stage_j/to_render/`, which git ignores.

| Folder | Files | Used for |
| --- | --- | --- |
| `tonex/` | 240 dry guitar clips, 48 kHz, 107 min. The same input as for Emissary and the NAM captures | question 1 |
| `vocals/` | 5 files of about 28 min: the minute with most singing from 134 songs, 2 s of silence after each | question 2 |
| `ozone/` | 135 stereo mixes of drums, bass and vocals, 120 s, all at -23 LUFS | question 3 |

The vocals are the same songs and minutes as in Stage D's follow-up. One of its 135 songs has no singing and is left out; it was never flagged.

## Conditions

Renders go to `data/stage_j/rendered/<condition>/`, with the same file names, as WAV or FLAC.

| Condition | Settings | Compared with |
| --- | --- | --- |
| `tonex_clean`, `tonex_crunch`, `tonex_high` | TONEX captures of the same three Emissary settings that NAM copied, amp only. Cabinet, effects and noise gate off. The study's own cabinet is added afterwards | `conv_*`: Emissary itself |
| `melodyne` | Correct Pitch macro on all notes: Pitch Center 70%, Pitch Drift 35%, nearest semitone | the untouched vocal in the same mix |
| `autotune` | Retune speed 0, chromatic, Humanize and Flex-Tune 0, one input type for all songs | the same |
| `ozone_master` | Stabilizer, then Maximizer, at their defaults. One Maximizer threshold for all songs, set so that the median song reaches about -9 LUFS | the untouched mix |
| `ozone_stem_eq` | Only Stem EQ: +3 dB around 3 kHz on the vocal stem. It has to separate the mix to do that | the same |
| `ozone_unlimiter` | Only Unlimiter, at its defaults, on the `ozone_master` renders, because it is made for squashed audio | the same |

- **No assistants.** Ozone's Master Assistant picks settings for each song, which could not be repeated.
- **I have not seen these plugins yet.** If a control has another name or range, the closest one is used and logged here before anything is scored.
- **If Auto-Tune is not installed,** MAutoPitch may take its place. It is then reported under its own name, and says nothing about Auto-Tune.

**Is the TONEX capture good enough?** Its error against Emissary (ESR, after matching level) must have a median of 0.05 or less over the 240 clips. The NAM captures had 0.0015, 0.0016 and 0.0078. The plugin's input trim is set once per tone, where 12 clips match Emissary best. A capture that misses the limit, or a ready-made Tone Model, is reported as another amp and does not answer question 1.

## Scoring

- **The nine detectors of Stage D and WhyFlagged 0.4.0,** with the same code and loudness (-14 LUFS). The controls are scored again in the same run. Detectors hear the stereo mixes in mono, as before; WhyFlagged hears the stereo.
- **TONEX** is scored on the 240 clips, and in 135 full mixes with the guitar as loud as the rest.
- **Tuned vocals** are matched in level to the original and put back into the mix.
- All nine detectors passed the quality gate at 30 s and 120 s in Stage D (at least 80% of AI and at most 10% of human songs flagged). It is not repeated.
- **Nothing is scored until `src/stage_j.py check` finds no problem in that condition.** It looks for missing, short, silent, unprocessed and shifted files, and for the holes an expired trial leaves.

## Tests

Exact McNemar at threshold 0.5, and the 95% Newcombe interval of the difference, as in Stage D.

| Question | Main tests | Holm correction over |
| --- | --- | --- |
| 1 | every detector, clips and mixes | the three tones, per detector |
| 2 | the 60 s transformer `ast60` on full mixes, where Stage D found the effect | the two tools |
| 3 | every detector | the three conditions, per detector |

The other detectors in question 2 are secondary, corrected over the two tools per detector. WhyFlagged is tested the same way, with "names a decoder" as the flag.

**What the results are called:**
- **Raises flags:** corrected p below 0.05, and more flags after than before.
- **Safe:** the upper end of the interval is below +5 points.
- **Not settled:** neither.

**What these numbers can settle:** with 134 songs and 9 flagged before, "safe" allows about 3 new flags if 3 others go away. "Raises flags" takes about 7 new ones with none lost. A condition with missing files is described, not tested.

## Predictions

1. **TONEX is safe** on every detector, in clips and in mixes, and WhyFlagged names no decoder. IK does not publish the network, but amp captures work sample by sample and need no upsampling. NAM and LSTM captures were not flagged either.
2. **Auto-Tune raises flags on `ast60`,** to between 14 and 20 songs from 9. Stage D's open tool reached 19 with hard tuning.
3. **Melodyne does not,** at 9 to 14 songs. Stage D's natural tuning reached 16, but Melodyne should leave fewer traces.
4. **`ozone_master` is safe** on all nine, as Matchering and OTT were.
5. **`ozone_stem_eq` is the riskiest of the three.** Separated stems got flagged on `ast60` in Stage B. In a full mix I expect fewer than 5 points more, but not a clear "safe".
6. **WhyFlagged names a decoder in at most 2 songs** of any Ozone condition.

## Rejected songs

These are single cases. They come from people who were rejected, so they cannot say how often distributors are wrong.

**A song counts if** the maker says no AI generator was used and shows a project file, session video or stems, and the rejection message names AI. The file must be the one that was uploaded. A released or streamed copy is scored too, but marked as such.

**For every song:**
1. All nine detectors, `whyflagged scan`, and `whyflagged explain` if an open detector flags it, with stems if there are any.
2. The same for up to two songs by the same artist that were not rejected.
3. Distributor, date, wording of the message, and whether it was reversed.

All cases are reported, also those where nothing is found. No rule or detector is changed because of them. Scores are published only with the maker's permission, and audio never.

**Prediction:** the open detectors flag at most one in four of them, and WhyFlagged explains fewer than that.

**Public cases to start with:** the EP *Pillars* by Zao ([flagged by TuneCore](https://lambgoat.com/news/52867/zao-flagged-by-tunecore-for-using-generative-ai-delaying-new-release/), later cleared) and "Who Can Be Against Me" by Papa Michigan ([rejected by TuneCore](https://jamaica-gleaner.com/article/entertainment/20261005/ai-false-positive-becoming-more-common-music)).

## Making the renders

Start each trial only when there is time to finish it. TONEX has no time limit, so it goes first.

### TONEX

**Capture Emissary three times.** TONEX Modeler plays a test signal, and REAPER sends it through Emissary and back over BlackHole. This is the plan as first written; the route that was used is under [Changes](#changes-to-this-protocol). I had not tried it; [a public project](https://github.com/johnborillo/tonex-nam-bridge) does the same with NAM models.

1. **REAPER:** choose BlackHole 2ch as the audio device. Make one track with mono input 1, armed, monitoring on, Emissary as its only effect. Turn off its master send and add a mono hardware output to channel 2.
2. **TONEX Modeler:** choose BlackHole 2ch, output 1, input 2, and the same sample rate as REAPER. Capture an amp without a cabinet, at the best training quality.
3. **Emissary:** start from a fresh instance and change only this. REAPER's "UI" button shows the exact values.

| Name of the capture | Channel | Change |
| --- | --- | --- |
| `clean` | clean | clean gain 0.35 |
| `crunch` | clean | clean gain 1.0 |
| `high` | lead | lead gain 0.6 |

**Then render the 240 clips through each capture.** This should work from Python without a DAW, as it does with other plugins here. If TONEX does not allow it, use REAPER's batch converter with TONEX as the effect.

### Melodyne

For each of the five files in `vocals/`: open it in the standalone app, select all notes, apply the macro with the settings above, and export a WAV at 44.1 kHz with the same name to `rendered/melodyne/`. Do not move the start of the file.

### Ozone and Auto-Tune

Install the VST3 versions and open each once to start the trial. The rest should work from Python too; otherwise use REAPER's batch converter.

### Check

```bash
.venv/bin/python src/stage_j.py check            # everything that is there
.venv/bin/python src/stage_j.py check melodyne   # one condition
```

The renders need about 14 to 18 GB. 46 GB were free when this was written.

## Changes to this protocol

**29 Dec 2026, TONEX captures.** Made before anything was rendered or scored.

- **BlackHole 16ch instead of 2ch,** at 44.1 kHz. The Modeler insists on an instrument input and two monitor outputs, and they need channels of their own. Send: output 1. Return: input 2. Instrument: input 10, silent. Monitors: outputs 15 and 16.
- **Pan instead of a hardware output.** The REAPER track goes to the master and is panned fully right, so Emissary's output reaches only channel 2.
- **The first `clean` capture was thrown away,** and its training stopped soon after it began. The track was still centred, so Emissary's output also went back into its own input. The capture showed an echo every 1,538 samples (35 ms), as a simulated loop does. In the three captures that are kept, that echo is gone. They have no clipping and no dropouts.
- **Settings read back from the REAPER project:** clean gain 0.353 instead of 0.35 for `clean`; clean gain 0.501 instead of 0.5 for `high`, where that channel is not in use. Everything else is as planned.

**29 Dec 2026, TONEX models and renders.** Nothing had been scored yet; only the error against Emissary was measured.

- **Training quality:** the Modeler's normal setting (its files say accuracy level 2). It advises extended training only on an NVIDIA graphics card, so it was not used. Training took 50, 45 and 34 minutes.
- **Plugin settings:** TONEX plugin 2.5.0 with one of the three captures, cabinet, noise gate and effects off. The settings were chosen by hand in the plugin's window and saved. Python then rendered the clips.
- **Input level:** left as it is. Of the steps tried from -12 to +12 dB on 12 clips, 0 dB fitted best for all three.
- **Polarity:** the captures come out upside down compared with Emissary, so the renders are turned back.
- **All three captures pass the limit of 0.05,** and `src/stage_j.py check` finds no problem in the 720 renders:

| Capture | Median error over 240 clips | Worst clip | TONEX's own figure |
| --- | ---: | ---: | ---: |
| `clean` | 0.017 | 0.105 | 0.160 |
| `crunch` | 0.023 | 0.090 | 0.093 |
| `high` | 0.026 | 0.113 | 0.057 |

They are close copies, but not as close as the NAM captures (0.0015, 0.0016 and 0.0078). How TONEX works out its own figure is not known.

**29 Dec 2026, scoring TONEX.** Written after a trial on 12 clips and 12 mixes that looked only at speed and at Emissary's scores, which matched the main study to within 0.001. The script is `src/stage_j_score.py`.

- **Mixes:** each song gets the same guitar medley as in the main study, as loud as the rest.
- **Short clips** are repeated to fill a detector's window, as in Stage D.
- **Tests:** clips and mixes are tested separately, each with its own Holm correction over the three tones.
- **"Names a decoder"** means WhyFlagged labels the file as EnCodec, a 44.1 or 48 kHz upsampler, or Suno. The time-stretching label does not count.

**29 Dec 2026, Melodyne renders.** Written before any tuned vocal was scored.

- **Version:** Melodyne 5.4.2 studio, 30-day trial, standalone app.
- **Algorithm:** Melodic for all five files. The protocol had not named one. Left to itself, Melodyne chose a polyphonic algorithm for the first two files, probably because some songs have harmonies in the vocal. Its manual recommends Melodic for singing, and Stage D's tool also followed one voice at a time. Where voices overlap, Melodic can pick the wrong note.
- **Macro:** as planned, on all notes: Pitch Center 70%, Pitch Drift 35%, "Snap to chord scale" off.
- **Export:** WAV, 44.1 kHz, 24-bit. All five files have exactly the length of the originals, and `check` found no problem in any of the 134 songs.

**29 Dec 2026, scoring tuned vocals.** Also written before scoring.

- **Mixes:** drums and bass of the same minute, plus the vocal, at -14 LUFS. The control uses the file Melodyne was given, so the two differ only by Melodyne.
- **Correction:** Holm runs over the two tuning tools, and Auto-Tune is still missing. Until then p is doubled, which is the most Holm can do to it.
- **Only full mixes are scored,** as the tests above say. Stage D also scored bare vocals.

**29 Dec 2026, Ozone settings.** Written before any Ozone render was made or scored. Only short tests on two songs had been run, to see that the plugins work and whether they mute the sound.

- **Version:** Ozone 12.2.0, trial, on macOS 27.3. The single-module plugins (Stabilizer, Maximizer, Stem EQ, Unlimiter) run from Python, without a DAW.
- **"At their defaults" would have done nothing:** Stabilizer and Unlimiter load with an amount of 0. They now use the amounts of iZotope's own starter presets: Stabilizer 50% ("Basic Starter"), Unlimiter 75.1% with a threshold of -0.1 dB ("Basic Start"). Two other settings in "Basic Starter", its mode and automatic gain, cannot be reached from Python and stay as they load.
- **Maximizer:** as it loads, with its ceiling at 0 dB. Ozone 12 has an input gain where I had written threshold. It is set once for all songs, on every third song.
- **Stem EQ:** one bell on the vocal stem, 3 kHz, +3 dB, Q 0.71.
- **Unlimiter renders are saved 12 dB lower,** because it can push peaks above full scale. Loudness is matched before scoring anyway. I had first written 6 dB, but one song went 6.7 dB over; the 14 files made that way were rendered again.
- **Maximizer gain: 14.8 dB.** On every third song (45), the median reached -9.6 LUFS at 14 dB and -8.0 at 16 dB.
- **Checked:** Stabilizer and Maximizer in one process give exactly the audio they give one at a time (two songs). macOS warns that the modules might clash.
- **Scoring:** the untouched mixes are scored again next to the three conditions. Detectors hear mono, WhyFlagged the stereo render. Holm runs over the three conditions, per detector.
- **Check of the 405 renders:** no gaps, shifts or missing files. One file counts as "not processed": Stem EQ on "Skelpolu - Resurrection". That song has no singing, so an EQ on the vocal stem has almost nothing to change. It stays in, so that all three conditions keep the same 135 songs. Decided before scoring.

**30 Dec 2026, Auto-Tune settings.** Written before any Auto-Tune render was scored. Only short tests on two songs had been run, to see that the plugin works, keeps time and does not mute the sound.

- **Version:** Auto-Tune Pro 11.6.0, trial, on macOS 27.3. It runs from Python, without a DAW.
- **Settings:** Auto mode, Modern (Classic off), Chromatic, Retune Speed 0 ms, Humanize 0, Flex-Tune 0, no added vibrato, formant correction on. Only the Retune Speed had to be changed, from 20. The rest is how the plugin loads.
- **Input type:** Alto-Tenor for all songs, as it loads. On two songs, Soprano and Low Male came equally close to the nearest semitone.
- **It is much harder than the Melodyne setting.** In those two songs, the median distance from the nearest semitone fell from 14 to 4 cents and from 6 to 1.
- **Repeat runs** differ only by rounding (-214 dB).
- **Scoring:** same songs, mixes and detectors as for Melodyne. Holm now runs over both tools, which replaces the doubled p for Melodyne. The untouched and Melodyne mixes keep their scores of 29 Dec on the four SpecTTTra detectors and AST 60 s; the rest is computed again for all three.
- **Check of the renders:** no problem in any of the 134 songs. Nothing was muted, and no sound was added in silent passages.

**30 Dec 2026, Auto-Tune on new songs.** The first Auto-Tune test was not settled: 14 songs against 9 on AST 60 s, five gained and none lost. This is a second test, on songs the study has not used. Written after that result, and before any new song was tuned or scored.

- **Only the new songs count.** The two tests are not pooled for the verdict, because the second one was only added after seeing the first.
- **Songs:** [RawStems v3](https://huggingface.co/datasets/yongyizang/RawStems), raw multitracks from the Cambridge-MT library. All songs with a lead vocal, drums and bass, at least 80 seconds long, by artists that are not in the study: 294 songs by 195 artists. Songs with the same title as one in the study are left out too, and so are artists with several such titles, because they may be the same band under another name.
- **Minute:** the one with most singing, as before, but from the whole song.
- **Vocal:** all lead vocal tracks added up, in mono. Backing vocals are left out, so Auto-Tune mostly follows one voice. In the first test they were part of the vocal.
- **Mix:** drums, bass and vocal, at the median balance of the first test's 134 songs: vocal 2.6 dB below drums and bass, drums 0.2 dB above bass. No other processing. These mixes are rougher than those of the first test, which used finished stems.
- **Auto-Tune:** version and settings as above. The tuned vocal is matched in level to the untouched one.
- **Left out before scoring:** songs whose lead vocal is silent in that minute, or whose drums and bass both are, and songs that cannot be read. Nothing is left out after scoring.
- **Main test:** AST 60 s, tuned against untouched, exact McNemar, one test, no correction. The names of the results stay the same: raises flags, safe, not settled.
- **Secondary:** the other eight detectors and "names a decoder", Holm over the nine.
- **How sure can it get?** If the true effect is as large as in the first test, the chance of a clear result is about 75 to 95%.
- **Prediction:** it raises flags on AST 60 s, with 6 to 18 songs gained and at most 3 lost. The other eight stay without a significant rise.
- **What came back:** 292 songs. Two of the 294 were left out by the rule above: one with a silent lead vocal and one with silent drums and bass in that minute. The check found no problem in any tuned vocal, and no sound was added in silent passages. Written before scoring.
