# Stage I: two comb mistakes of WhyFlagged

Written 29 Dec 2026, before any of the test audio below was measured. The rules were chosen on audio the study already had.

## The mistakes

1. **ACE-Step 1.5 is called mains hum.** All 30 songs in [Stage G](STAGE_G_GENERATORS.md).
2. **Human songs are said to carry a decoder's comb.** 4 of 200 electronic songs in [Stage H](STAGE_H_ELECTRONIC.md).

**A cause of the second one, found today:** time-stretching with a phase vocoder. On 12 clean human songs, `librosa.effects.time_stretch` made WhyFlagged 0.3.1 name a decoder in 23 of 24 tries at 44.1 kHz and 20 of 24 at 48 kHz. Rubber Band and Pedalboard's stretch and pitch shift never did. So the mistake is wider than 4 songs in 200.

## New rules

**ACE-Step 1.5.** Mains hum is flat: every tooth at a multiple of 50 Hz is equally high, and there is nothing halfway between them. ACE-Step 1.5 stands out at multiples of 250 Hz, or has teeth at 25, 75, 125 Hz and so on as well. If no other decoder is named, the new label needs all of these:

- the teeth at every 25 Hz have a strength of 7 or more, and at least half that of the strongest comb in the file;
- the teeth at multiples of 250 Hz are higher than the other multiples of 50 Hz (Welch's t of 3 or more, and 1 or more for the odd and the even multiples separately), **or** the teeth halfway between the multiples of 50 Hz have a strength of 7 or more.

**Time-stretching.** Its window of 2048 samples really gives teeth every 21.53 Hz (23.44 Hz at 48 kHz), twice as dense as those of a stem separator. If a file gets the 44.1 or 48 kHz decoder label, and the teeth halfway in between are at least 0.6 times as high as all teeth of the 43.07 (46.88) Hz comb, the label becomes "time-stretching". That is a note and no warning.
Udio's comb is just as dense, but it is only in the difference between left and right. So a 48 kHz comb there keeps its decoder label if the sum of left and right has less than 0.75 of its strength.

**What no rule can tell apart:** stretching with a window of 1024 samples leaves the same comb as HTDemucs. The text for that comb has to name time-stretching as a possible source.

If the sum looks stretched, the difference is still checked for Udio's comb, but for no other.

## Test audio

| Set | Files |
| --- | ---: |
| ACE-Step 1.5 songs made by others: 2 seeds for each of 10 kinds of music and 5 prompt languages, from [ace-step-multilingual](https://huggingface.co/datasets/jacobrrak/ace-step-multilingual), all instrumental | 100 |
| The same as 192 kbps MP3 | 100 |
| ACE-Step 1.5 songs with vocals, made here with new seeds | 8 |
| Human songs from the Free Music Archive, by artists not used before: electronic / other | up to 215 / 215 |
| Guitar takes through amps, slowed down so that their 60 Hz hum lies at 50 Hz | 200 |
| 200 of the new human songs with a 50 Hz mains buzz added: a random pulse shape and level, up to 0.04% off pitch | 200 |
| 40 of the new human songs, stretched with librosa, in stereo, at 44.1 and 48 kHz, by 0.8, 0.95, 1.1 or 1.4 | 80 |

## When a rule goes in

**ACE-Step 1.5**, if all hold:
1. It names at least 50 of the 100 songs by others, and at least 40 as MP3.
2. It is given to at most 1% of the new human songs, of the guitars, and of the songs with added buzz.

**Time-stretching**, if both hold:
1. At most 8 of the 80 stretched files are still said to carry a decoder's comb.
2. No set of real decoder audio in `src/check_whyflagged.py`, and none of Stage G's Udio and YuE sets, loses more than 2 points or one file, whichever is more.

The 8 songs with vocals, stretching with a 1024 window, and the false decoder labels in the new human songs under the old and the new rules are described without a limit. A rule that fails stays out. It is not adjusted and tried again on the same audio.

## Predictions

1. ACE-Step 1.5 is named in 60 to 85% of the WAV files by others.
2. No file with hum and at most one human song gets that label.
3. Stretched files with a decoder label fall from more than 70% to under 5%.
4. The new rules halve the false decoder labels in new electronic songs at best. Stretching explains only some of them.

## Changes to this protocol

- **29 Dec 2026, before any test audio was measured:** the guitars were first meant to be dry takes that had no part in choosing the rules. There are none left. The amp versions are of the same takes, so they are only partly new; the songs with added buzz were put in for that reason.
- **29 Dec 2026, before any test audio was measured:** the rule for Udio first asked for less than 5.5 of the comb in the sum. On known audio that took the label from 5 of 12 Udio v1 songs. The share separates better: at most 0.68 in 59 Udio songs, 0.89 or more in 9 of 10 stretched ones.
- **29 Dec 2026, before any test audio was measured:** 8 songs with vocals and not 14, because rendering slowed down the computer while it was in use.
- **Rules fixed on 29 Dec 2026,** `whyflagged/diagnostics.py` with git hash `044a0c339453`.

## Result of the first test, 29 Dec 2026

- **Time-stretching:** 1 of 80 stretched files is still said to carry a decoder's comb, before it was 57. The other check, real decoder audio, was still running when this was written.
- **ACE-Step 1.5 failed.** It named 37 of the 100 songs by others, where 50 were needed. As MP3 it named 51 (40 needed), and it went to 1 of 393 human songs and none of 391 files with hum. **This version stays out.**

## Second version of the ACE-Step 1.5 rule

Written 29 Dec 2026, before any of the audio in this section was downloaded or measured.

**Why the first one missed songs:** it asked for strong teeth every 25 Hz. In many songs the teeth between the multiples of 50 Hz are missing. Their comb is just as uneven, but it did not count as strong.

**The new rule.** If no other decoder is named, the label needs all of these:

- the teeth at every 25, 50 or 250 Hz, whichever is strongest, have a strength of 7 or more, and at least 0.7 times that of the strongest comb in the file;
- the teeth at multiples of 250 Hz are higher than the other multiples of 50 Hz (Welch's t of 4 or more, and 1 or more for the odd and the even multiples separately), **or** both the 25 Hz comb and the teeth halfway between the multiples of 50 Hz have a strength of 7 or more.

It was chosen on everything measured so far. There it names 61 of the 100 songs by others, 28 of 30 of Stage G, and 2 of about 1,800 other files.

**New audio, and what it takes.** All must hold:

| Set | Files | Needed |
| --- | ---: | --- |
| The other 150 songs of the same collection (same prompts, other seeds) | 150 | at least 75 named |
| The same as 192 kbps MP3 | 150 | at least 75 named |
| Human audio in `src/check_whyflagged.py`, without the dry guitars, which were used for choosing | about 870 | at most 1% named |
| Other guitar takes through amps, their hum moved to 50 Hz | 200 | at most 1% named |
| The new human electronic songs with a 50 Hz buzz added | 202 | at most 1% named |
| Real decoder audio in `src/check_whyflagged.py` | all | no set loses more than 2 points or one file |

**There is no third version.** If this one fails, the tool keeps calling it hum and the text keeps the warning. Prediction: 55 to 65% of the WAV files, 70 to 80% of the MP3s.

Rules fixed: `whyflagged/diagnostics.py` with git hash `1b5c8562d53f`.

## Result of the second test, 29 Dec 2026

| Set | Named | Needed | |
| --- | ---: | --- | --- |
| 150 new songs | 108 | at least 75 | passed |
| The same as MP3 | 121 | at least 75 | passed |
| Guitars, hum at 50 Hz | 0 of 200 | at most 1% | passed |
| Electronic songs with added buzz | 1 of 202 | at most 1% | passed |
| Human audio in `src/check_whyflagged.py`, without the dry guitars | **10 of 871 (1.15%)** | at most 1% | **failed** |
| Real decoder audio | no set lost more than one file | two points or one file | passed |

**The ACE-Step 1.5 rule is out,** and there is no third version. All 10 false alarms are songs with a held synth chord added.
**The time-stretching rule is in.** It cost one of 49 BigVGAN vocals and one of 40 Udio songs from 2025, which is the most that was allowed.
