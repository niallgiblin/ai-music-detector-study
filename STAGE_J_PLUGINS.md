# Stage J: commercial plugins

Rules and predictions were written first: [STAGE_J_PROTOCOL.md](STAGE_J_PROTOCOL.md). **All four plugins are done.** Songs a distributor really rejected are still open.

## TONEX: does an AI amp capture get human guitar flagged?

29 Dec 2026. **No.** By the protocol's rule, TONEX is safe on all nine open detectors, in all three tones, on guitar alone and in full mixes. WhyFlagged named no decoder in any file.

The same human guitar takes went through the real plugin (Ignite Emissary) and through a TONEX capture of it, at three settings. Both got the same cabinet.

**Files flagged by at least one of the nine detectors:**

| Tone | Guitar alone (240): TONEX | Emissary | Full mixes (135): TONEX | Emissary |
| --- | ---: | ---: | ---: | ---: |
| Clean | 44 | 41 | 13 | 14 |
| Crunch | 35 | 36 | 6 | 14 |
| High gain | 18 | 15 | 5 | 10 |

This table is a description. The tests were done per detector: 54 comparisons, none with a significant rise.
"Safe" means the 95% interval rules out a rise of 5 points or more. The highest upper end was +4.3 points.

**The guitar clips get flagged a lot either way.** The amp model is not the reason: the real Emissary gets nearly the same count.

### The one detector that moves

Eight of the nine detectors change their verdict on at most 5 of 240 clips and 2 of 135 mixes in any tone. Three of them never do: `lofcz`, AST 60 s and the Fourier detector fitted on a codec. The ninth, the Fourier detector fitted on Suno/Udio, changes more, in both directions:

| Tone | Clips: only TONEX flagged | Only Emissary | Mixes: only TONEX flagged | Only Emissary |
| --- | ---: | ---: | ---: | ---: |
| Clean | 7 | 5 | 4 | 5 |
| Crunch | 5 | 6 | **0** | **10** |
| High gain | 4 | 0 | 4 | 8 |

- **In crunch mixes TONEX is flagged less:** 2 songs against 12 (corrected p = 0.006). I did not predict that, and did not test why. It is no reason to use TONEX against flags.
- This is the detector that also flipped on inaudible changes in [Stage F](STAGE_F_INAUDIBLE.md), so a single flag from it says little.

### How the prediction did

| Prediction | Result |
| --- | --- |
| 1. TONEX is safe on every detector, in clips and in mixes, and WhyFlagged names no decoder | **Right** |

### Limits

- **One amp, three settings, one cabinet.** Captures of other amps, or with TONEX's own cabinets and effects, were not tested.
- **The captures are close, not exact:** median error 0.017, 0.023 and 0.026, where the limit was 0.05 and NAM had 0.0015 to 0.0078. The clean capture is also 7 to 8 dB quieter above 16 kHz.
- **"Safe" is judged per comparison.** With the interval widened for three tones, four of the 60 rows (54 for detectors, six for WhyFlagged) end between +5.0 and +5.7 points: three on the Suno/Udio Fourier detector, one on the cepstral one.
- These are open detectors. What a distributor's own detector does is not known.

### Checks

- Emissary was scored again next to TONEX. The four SpecTTTra detectors gave the main study's verdict on every clip and mix; the largest score difference was 0.005.
- All 720 renders were checked for gaps, shifts and unprocessed audio, and none had any.

```bash
cd src
../.venv/bin/python stage_j.py check tonex_clean tonex_crunch tonex_high
../.venv/bin/python stage_j_score.py final
for s in clips mixes; do for d in cpu spec ast; do ../.venv/bin/python stage_j_score.py $d $s; done; done
../.venv/bin/python stage_j_score.py summary
```

Results: [stage_j_tonex.csv](results/stage_j_tonex.csv), scores per file in [results/stage_j/](results/stage_j/).

## Melodyne: does gentle tuning get a human song flagged?

29 Dec 2026. **Not on the detector where Stage D found the effect.** AST 60 s flags 10 of 134 songs with the vocal tuned in Melodyne, and 9 with it untouched. That is safe by the protocol's rule: the 95% interval ends at +4.0 points.

One minute per song: drums, bass and vocal, with the vocal untouched or tuned in Melodyne 5.4.2 (Pitch Center 70%, Pitch Drift 35%, all notes).

| Detector | Tuned | Untouched | Only tuned / only untouched | 95% interval, points | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| **AST 60 s (main test)** | **10** | **9** | 1 / 0 | -2.3 to +4.0 | **Safe** |
| Fourier, fitted on Suno/Udio | 8 | 2 | 7 / 1 | -0.1 to +9.8 | **Not settled** |
| SpecTTTra gamma 120 s | 3 | 3 | 1 / 1 | -3.7 to +3.7 | Safe |
| SpecTTTra alpha 5 s | 3 | 3 | 0 / 0 | -3.0 to +3.0 | Safe |
| Cepstral, fitted on a codec | 1 | 1 | 0 / 0 | -3.1 to +3.1 | Safe |
| The other four | 0 | 0 | 0 / 0 | -2.8 to +2.8 | Safe |

WhyFlagged named no decoder in any mix, tuned or not.

### The one that is not settled

The Fourier detector fitted on Suno/Udio flags 8 tuned songs against 2 (p = 0.07, doubled 0.14). Its scores also shift upwards over all songs, so this may be real.

It hears every song through a low-bitrate MP3 step. Without that step it flags 4 tuned songs and 5 untouched. I looked at that only after seeing the result. It fits [Stage F](STAGE_F_INAUDIBLE.md), where the same detector flipped on inaudible changes and that step appeared to be the cause.

### Against Stage D's open tool

On the same songs and the same detector, [Stage D](STAGE_D_PRODUCER_TOOLS.md)'s natural tuning took AST 60 s from 9 flags to 16. Melodyne flags 6 of those 16 fewer and adds none (p = 0.03, a comparison I had not planned). So Stage D's result should not be read as a result about Melodyne.
Why they differ was not tested. It could be the way they change the pitch, or how strongly they tuned.

### How the prediction did

| Prediction | Result |
| --- | --- |
| 3. Melodyne does not raise flags on AST 60 s, at 9 to 14 songs | **Right.** 10 |

### Limits

- **The tuning is gentle.** In the 90 songs with a clear pitch, the typical distance from the nearest semitone fell from 19 to 14 cents. Hard settings were not tested.
- **In four songs at least half of the vocal came back unchanged,** probably because Melodyne leaves sounds without a clear pitch alone.
- **One algorithm for all songs.** Melodic follows one voice at a time, and some of these vocals have harmonies.
- **Mixes of drums, bass and vocal,** without the other instruments. Bare vocals were not scored.
- **The correction runs over both tuning tools.** With Auto-Tune added on 30 Dec, no verdict here changed.

### Checks

- The untouched mixes were scored again: AST 60 s gave Stage D's verdict on all 134 songs.
- All 134 tuned vocals were checked for gaps, shifts and unprocessed audio, and none had any.

```bash
cd src
../.venv/bin/python stage_j.py check melodyne
for d in cpu spec ast; do ../.venv/bin/python stage_j_score.py $d tuned; done
../.venv/bin/python stage_j_score.py summary_tuned
```

Results: [stage_j_tuned.csv](results/stage_j_tuned.csv).

## Auto-Tune: does hard tuning get a human song flagged?

30 Dec 2026. **At most a little, on AST 60 s.** Two tests, both with the vocal at Auto-Tune's hardest setting:

| Test | Songs | Flagged tuned | Flagged untouched | Verdict |
| --- | ---: | ---: | ---: | --- |
| First: finished stems | 134 | 14 | 9 | **Not settled** |
| Second: new songs, raw multitracks | 292 | 4 | 1 | **Safe** |

### First test, on 134 songs: not settled

Five songs gained a flag and none lost one. That is too few to rule out chance (p = 0.06, corrected 0.125), and too many to call it safe.

The same minute per song as for Melodyne, with the vocal through Auto-Tune Pro 11.6.0: Retune Speed 0, chromatic, Humanize and Flex-Tune 0.

| Detector | Tuned | Untouched | Only tuned / only untouched | 95% interval, points | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| **AST 60 s (main test)** | **14** | **9** | 5 / 0 | -0.0 to +8.3 | **Not settled** |
| SpecTTTra gamma 120 s | 3 | 3 | 2 / 2 | -4.2 to +4.2 | Safe |
| SpecTTTra alpha 5 s | 3 | 3 | 0 / 0 | -3.0 to +3.0 | Safe |
| Fourier, fitted on Suno/Udio | 3 | 2 | 2 / 1 | -3.0 to +4.8 | Safe |
| Cepstral, fitted on a codec | 1 | 1 | 0 / 0 | -3.1 to +3.1 | Safe |
| The other four | 0 | 0 | 0 / 0 | -2.8 to +2.8 | Safe |

WhyFlagged named no decoder in any mix.

### Second test, on 292 new songs: safe

Same day. The first test could not settle it, so I ran a second one on songs the study had not used: raw multitracks from [RawStems](https://huggingface.co/datasets/yongyizang/RawStems) (Cambridge-MT library), by 195 artists. The rules were written before any of these songs was tuned or scored, and only the new songs count for this verdict.

**AST 60 s flags 4 of 292 songs with hard Auto-Tune, and 1 untouched.** By the protocol's rule that is safe.

| Detector | Tuned | Untouched | Only tuned / only untouched | 95% interval, points | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| **AST 60 s (main test)** | **4** | **1** | 3 / 0 | -0.6 to +3.1 | **Safe** |
| SpecTTTra gamma 120 s | 26 | 19 | 7 / 0 | +0.4 to +4.7 | Safe |
| SpecTTTra alpha 5 s | 16 | 12 | 5 / 1 | -0.6 to +3.6 | Safe |
| SpecTTTra alpha 120 s | 7 | 6 | 1 / 0 | -1.1 to +2.0 | Safe |
| Fourier, fitted on Suno/Udio | 9 | 10 | 7 / 8 | -3.3 to +2.6 | Safe |
| `lofcz` | 1 | 1 | 0 / 0 | -1.5 to +1.5 | Safe |
| The other three | 0 | 0 | 0 / 0 | -1.3 to +1.3 | Safe |

WhyFlagged named no decoder in any mix.

**"Safe" here means a rise of 5 points or more is ruled out. It does not mean no effect at all:**

- **The scores of AST 60 s rise again** over the songs as a whole, a little less than in the first test.
- **All changes on AST 60 s go one way.** Over both tests, eight songs gained a flag and none lost one. Pooled, that would be p = 0.008. The protocol rules out pooling, because I only added the second test after seeing the first, so this is a hint and not a result.
- **SpecTTTra gamma 120 s gained seven songs and lost none** (p = 0.016, corrected 0.14). In the first test it was 2 and 2.

**These songs sit further from the line.** Untouched, AST 60 s flags 0.3% of them, against 6.7% in the first test. So a small push carries fewer of them over it. The likely reason is the material: raw recordings at a fixed balance here, finished stems there. I did not test that. **For finished productions, the first test is the closer match, and it stays not settled.**

### Two signs in the first test that the rise is real

I looked at both only after seeing the first result, so they do not change its verdict.

- **The scores of AST 60 s go up over the songs as a whole,** not only in the five that crossed the line. Four other detectors shift upwards too, without more flags.
- **It hits the same songs as Stage D's open tool.** [Stage D](STAGE_D_PRODUCER_TOOLS.md)'s hard tuning got 19 of these songs flagged, and all 14 from Auto-Tune are among them.

### How the prediction did

| Prediction | Result |
| --- | --- |
| 2. Auto-Tune raises flags on AST 60 s, to between 14 and 20 songs | **Half right.** 14 songs, but the rise is not significant |
| Second test: it raises flags on AST 60 s, 6 to 18 songs gained, at most 3 lost | **Wrong.** 3 gained, none lost, and safe by the rule |
| Second test: no significant rise on the other eight | **Right** |

### Limits

- **One setting, the hardest.** Auto-Tune at a gentle speed was not tested. Melodyne above was gentle, so the two results do not compare the two products.
- **How hard:** in 24 songs with a clear pitch, from every third song, the typical distance from the nearest semitone fell from 19 cents to 1. Melodyne left 13. In the second test it fell from 14 to 1 (19 songs measured).
- **Chromatic, one input type for all songs.** Real productions choose the key and the voice type.
- **The second test tuned lead vocals only.** Backing vocals were left out, and so were guitars, keys and synths.
- **"Safe" is judged per comparison.** In the first test, with the interval widened for two tools, SpecTTTra gamma 120 s ends at +5.04 points and the Suno/Udio Fourier detector at +5.7.

### Checks

- All 134 and all 292 tuned vocals were checked for gaps, shifts and unprocessed audio, and none had any. The trial added no sound in silent passages.
- Of the 294 new songs chosen, two were left out before scoring: one had a silent lead vocal in its minute, one had silent drums and bass.
- The Fourier, cepstral and `lofcz` scores of the untouched and Melodyne mixes were computed again and came out identical. Their other scores are those of 29 Dec.

```bash
cd src
../.venv/bin/python stage_j.py autotune
../.venv/bin/python stage_j.py check autotune
for d in cpu spec ast; do ../.venv/bin/python stage_j_score.py $d tuned; done
../.venv/bin/python stage_j_score.py summary_tuned
```

```bash
# second test; `fetch` downloads about 24 GB
../.venv/bin/python stage_j_new.py choose
../.venv/bin/python stage_j_new.py fetch
../.venv/bin/python stage_j_new.py tune
../.venv/bin/python stage_j_new.py check
for d in cpu spec ast; do ../.venv/bin/python stage_j_score.py $d new; done
../.venv/bin/python stage_j_score.py summary_new
```

Results: [stage_j_tuned.csv](results/stage_j_tuned.csv) for the first test, together with Melodyne, and [stage_j_autotune_new.csv](results/stage_j_autotune_new.csv) for the second.

## Ozone: does mastering with Ozone 12 get a human song flagged?

29 Dec 2026. **No.** By the protocol's rule, all three Ozone treatments are safe on all nine open detectors. WhyFlagged named no decoder in any file.

135 full mixes by human musicians, 120 seconds each, untouched and after three treatments with Ozone 12.2.0:

| Treatment | What was done | Flagged by at least one of nine detectors |
| --- | --- | ---: |
| Untouched | nothing | 21 |
| Mastering | Stabilizer at 50%, then Maximizer, to about -9 LUFS | 17 |
| Stem EQ | +3 dB at 3 kHz on the vocal only | 22 |
| Unlimiter | 75%, on the mastered version | 21 |

This table is a description. The tests were done per detector: 27 comparisons, none with a significant change. The highest upper end of a 95% interval was +4.3 points, where 5 is the limit.

**Songs flagged, per detector:**

| Detector | Untouched | Mastering | Stem EQ | Unlimiter |
| --- | ---: | ---: | ---: | ---: |
| AST 60 s | 7 | 3 | 7 | 7 |
| SpecTTTra gamma 120 s | 8 | 8 | 9 | 8 |
| Fourier, fitted on Suno/Udio | 5 | 3 | 3 | 4 |
| SpecTTTra alpha 5 s | 2 | 2 | 3 | 2 |
| SpecTTTra alpha 120 s | 0 | 1 | 0 | 1 |
| Cepstral, fitted on a codec | 0 | 0 | 1 | 0 |
| The other three | 0 | 0 | 0 | 0 |

- **AST 60 s flags fewer mastered songs,** 3 against 7. That can be chance (p = 0.13, corrected 0.38), so it is no reason to master a song against flags.
- **Stem EQ separates the song into stems first,** and [Stage B](STAGE_B_TOOLCHAIN.md) found separated stems flagged on AST 60 s. In a full mix with one gentle EQ move, that did not happen: one song gained a flag and one lost it.

### How the predictions did

| Prediction | Result |
| --- | --- |
| 4. Mastering is safe on all nine | **Right** |
| 5. Stem EQ is the riskiest, with fewer than 5 points more but no clear "safe" | **Wrong.** It is safe on all nine, like the other two |
| 6. WhyFlagged names a decoder in at most 2 songs of any treatment | **Right.** None |

### Limits

- **One setting per treatment, the same for all songs.** Stabilizer and Unlimiter use the amounts of iZotope's own starter presets, because they load at 0%. Master Assistant, stronger settings and the other modules were not tested.
- **The Stem EQ move is small.** Muting or strongly raising a stem would leave more of the separation audible, and was not tested.
- **One of the 135 songs has no singing,** so Stem EQ changed almost nothing in it. It stayed in.
- **"Safe" is judged per comparison.** With the interval widened for three treatments, 7 of the 30 rows (27 for detectors, three for WhyFlagged) end between +5.2 and +5.6 points.
- These are open detectors. What a distributor's own detector does is not known.

### Checks

- The untouched mixes were scored again next to the treatments. All nine detectors gave Stage D's verdict on all 135 songs.
- All 405 renders were checked for gaps, which an expired trial would leave, and for shifts. None had any.

```bash
cd src
../.venv/bin/python stage_j.py calibrate
../.venv/bin/python stage_j.py ozone ozone_stem_eq ozone_master ozone_unlimiter
../.venv/bin/python stage_j.py check ozone_master ozone_stem_eq ozone_unlimiter
for d in cpu spec ast; do ../.venv/bin/python stage_j_score.py $d ozone; done
../.venv/bin/python stage_j_score.py summary_ozone
```

Results: [stage_j_ozone.csv](results/stage_j_ozone.csv).
