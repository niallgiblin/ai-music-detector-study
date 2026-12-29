# Stage J: commercial plugins

Rules and predictions were written first: [STAGE_J_PROTOCOL.md](STAGE_J_PROTOCOL.md). **TONEX and Melodyne are done.** Auto-Tune, Ozone and songs a distributor really rejected are still open.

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
- **Auto-Tune is still missing,** and the correction runs over both tools. It cannot change a verdict here: no uncorrected p is below 0.05.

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
