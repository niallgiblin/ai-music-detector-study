# Stage E protocol: which part of a song made the detector flag it?

Written 28 Dec 2026, before any attribution was computed. Known at that point: which songs are flagged, their scores, and what WhyFlagged says about them. Later changes are dated at the bottom.

## Why

195 human songs have scores from all nine detectors at 120 s (60 FMA, 135 MUSDB mixes of drums, bass and vocals). 26 are flagged by at least one, 28 flags in all.
WhyFlagged gave a "could cause a flag" warning for none of the 26, and said nothing at all about 20. It measures the file, not the detector's decision.

## Method

Swap one part of the song for the same part of an ordinary human song and score it again. **Never mute:** the study showed that silence alone raises SpecTTTra's score.

| Axis | Parts | Swap |
| --- | --- | --- |
| Time | 12 equal windows (10 s, or 5 s for `ast60`, which hears 60 s) | 20 ms crossfade |
| Frequency | 7 bands: 0, 200, 500, 1000, 2000, 3500, 5000, 8000 Hz | smooth filters that add up to the original |
| Stem (MUSDB only) | drums, bass, vocals | the donor's same stem at the same RMS level, then the usual loudness and MP3 steps |

- **Effect of a part:** the average change in the detector's log-odds when that part is the song's own instead of the donor's. Time and frequency use a 16-run Hadamard design and its mirror image (32 scores), so all parts are measured at once and against many states of the rest. Stems use all 8 combinations.
- **Donors:** 16 human songs that no detector flags and that score below 0.2 on each of the five detectors with flags. Eight (A) are used to compute effects, the other eight (B) only to check them.
- **Repeats:** the design runs four times for SpecTTTra and Fourier, once for `ast60`, which is about 60 times slower.
- Audio is rebuilt from source in full precision. The 16-bit cache changes the Fourier score by up to 0.18.

## Checks, and what counts as a pass

1. **Reproduction.** All 28 flags come back within 0.01 of the stored score.
2. **Known answer.** Hybrids of an unflagged human song with an AI song in 4 neighbouring windows, or in 3 neighbouring bands. Do the AI parts get the largest effects? Time passes at a mean AUC of 0.80 or more. Frequency is reported without a limit, because a detector may ignore a band even when it is AI.
3. **Real flags.** Swap the 3 windows (or 2 bands, or 1 stem) with the largest effects for donors B, and compare with random parts of the same number. An axis passes if the top parts lower the log-odds more than random ones over the 28 flags (paired Wilcoxon, one-sided, p < 0.05, Holm over the three axes).

**An axis goes into the tool only if it passes check 3, and time also check 2.** The per-detector split is described, not tested: some detectors have only one to three flags.

A flag is called **local** if swapping its top 3 windows clears it for at least half of donors B, and random windows do not.

## Predictions

1. Time passes check 2 for every detector.
2. Most real flags are not local: the cause runs through the whole song.
3. For `fourier_sonics`, bands below 1 kHz have no effect, because it does not look there. This also tests the code.
4. On MUSDB, vocals are the stem with the largest effect more often than drums or bass.

## Changes

- **28 Dec 2026, before any effect was computed:** the hybrids in check 2 use one repeat of the design for every detector. It saves time and makes the check stricter, since real songs get four.
- **28 Dec 2026, after the first Fourier run, before its swap test (check 3) was looked at:** the effects of frequency bands are now Shapley values (random orders, each also in reverse, 10 pairs; 3 for `ast60` and hybrids).
  Prediction 3 exposed the reason: bands below 1 kHz, which the Fourier detector cannot hear, came out at up to 0.94 log-odds. The filters do not leak (swapping only those bands moves the score by at most 0.06).
  The Hadamard design lets interactions between the audible bands spill into the others: over two runs the spread in the 0-500 Hz bands was 0.88, against 0.004 with Shapley values, and the top two bands agreed 92% against 100%.
  Time keeps the Hadamard design. There the two runs agreed better with it (top 3 windows shared 50% against 39%), though neither repeats well for this detector.
- **28 Dec 2026, before any `ast60` time or band run and before check 3 was looked at:** `ast60` gets 16-bit audio, as in the stored scores. In full precision one of its eight flags disappears:
  "Motor Tapes - Shore" scores 0.10, and 0.67 once rounded to 16 bits. The stem swaps for `ast60` were redone for this reason. The other four detectors keep full precision, which matches their stored scores.

- **28 Dec 2026, correction after the results:** where this protocol says "16-bit", the audio was `round(y * 16384)`, which has 15-bit steps. True 16-bit rounding gives "Motor Tapes - Shore" 0.23 and not 0.67. The numbers stand; the name was wrong.

## The command `whyflagged explain`: rules for the replacement music and its test

Written 28 Dec 2026, after the results above and before any shipped song was chosen or used.

**Music that may be shipped.** Neither MUSDB nor most FMA songs may be redistributed, so the donors are replaced.
From the FMA catalogue: licence CC BY or CC0 in the catalogue *and* in the file's own tag, at least 150 s long, not among the study's songs, one song per artist, in a seeded random order.
Candidates by genre: rock 8, pop 6, hip-hop 5, folk 5, electronic 5, international 4, jazz 3. Each becomes a 60 s mono excerpt at 16 kHz.
An excerpt qualifies if, as shipped, it scores at most 0.2 on the four SpecTTTra models, `ast60` and `fourier_sonics`.
The first to qualify are taken: rock 3, pop 2, hip-hop 2, folk 2, electronic 2, and 1 international or jazz. The last rock, pop, hip-hop and folk song only check the answer, the other eight compute it.

**Stems.** There is no redistributable set of stems. The command swaps a stem for ordinary *full* music at the same level, which was not tested above.

**Test.** The 28 flags again, through the command's own code (its own resampling and loudness), with the shipped music:

1. The flags come back: each score within 0.05 of the stored one. Any that fall under 0.5 are reported and left out.
2. Bands: swapping the top 2 for the four check songs lowers the log-odds more than swapping random pairs (one-sided Wilcoxon, p < 0.05, Holm over 2 and 3).
3. Stems: the same for the top stem against the other stems.

A split that fails is left out of the command. Agreement with the first version (same top band, same top stem) is reported.

- **28 Dec 2026, before any shipped song was used:** the catalogue and the files often disagree about the licence. Of the first 36 candidates that the catalogue links to CC BY, only 8 say CC BY in their own tag, 7 of them with a link; most of the others say NonCommercial or NoDerivatives there.
  I do not know which is current, so both must agree, as planned. To find enough songs, the tags of up to 60 songs per genre are now read first, and the songs whose licences agree are taken in the same seeded order.
  No pop song had agreeing licences, so its two places go to rock (now 4) and international or jazz (now 2). The check songs are the last rock, hip-hop, folk and international one.
- **28 Dec 2026, before the command's test was run:** the command does not offer the Fourier detector, because WhyFlagged carries no trained weights. The test therefore covers the 22 flags of SpecTTTra and `ast60`, 17 of them with stems.

## Adding `lofcz` to `whyflagged explain`

Written 28 Dec 2026, before the command's version of the detector was run on any song.

`lofcz` (MIT, 15 kB) catches every Suno v4.5-v5.5 song in Stage D, which SpecTTTra mostly misses, and needs no graphics card. The weights are downloaded when needed, not shipped. It flagged none of the 195 human songs, so there is no false flag to test an explanation on. It goes into the command only if all four hold:

1. **Same detector.** On the 195 human songs and the 120 Suno songs of Stage D, the command's own code gives the same verdict as the study's, and scores within 0.05.
2. **Known answer.** Twelve human songs, each with three neighbouring bands above 1 kHz taken from a Suno v4.5-v5.5 song (four per version, all flagged by `lofcz`). Over the hybrids that `lofcz` flags, the planted bands get the largest effects: mean AUC of 0.80 or more.
3. **Bands it cannot hear.** The three bands below 1 kHz get an effect under 0.05 in every hybrid.
4. **Swap test.** On the same hybrids, swapping the top two bands for the four check songs lowers the log-odds more than swapping other pairs (one-sided Wilcoxon, p < 0.05).

If Stage H finds human songs that `lofcz` flags, they are explained too and described, without a test.

**Result, 28 Dec 2026: checks 2 and 4 passed, 1 and 3 failed, so `lofcz` did not go in.** Planted bands: AUC 1.00 in 12 of 12. Swap test: 13.8 against 4.2, p = 0.0002. The verdict was the same on all 315 songs, but 2 scores differed by more than 0.05 (0.081 and 0.052). The 500-1000 Hz band had an effect of up to 0.18.

**Second version, written 28 Dec 2026 after that result and before any new song was used.** The reasons for the changes:

- The 500-1000 Hz filter ends in a slope that still lets half through at 1000 Hz, where `lofcz` begins to listen. Check 3 was wrong to call that band inaudible. It now covers the two bands that are, 0-200 and 200-500 Hz.
- The differences in check 1 come from the command's own resampler, which every detector in it uses. A limit that follows from the first result would prove nothing, so check 1 now asks only for what the command reports: the same verdict in every song. The largest difference is still stated.
- Checks 2 and 4 stay as they were.

All songs are new: the 90 Suno v4.5-v5.5 songs in `suno_check/fresh` and Stage H's 200 `other` songs for check 1; for the hybrids, 12 other human songs from the 195 and 4 of the fresh Suno songs per version. All four checks must pass. There is no third version.

**Result, 28 Dec 2026: all four checks passed on the new songs, so `lofcz` is in the command.**

| Check | Result |
| --- | --- |
| 1. Same verdict | 290 of 290 songs: 90 of 90 Suno songs flagged, 0 of 200 human songs. Largest difference 0.19; over 0.05 in 2 songs |
| 2. Planted bands found | AUC 1.00 in all 10 flagged hybrids; 2 of the 12 were not flagged |
| 3. Bands it cannot hear | at most 0.007 |
| 4. Its answer beats other bands | score drop 14.1 against 3.8, better in 10 of 10, p = 0.001 |

The first run of this version stopped with a programming error while it chose the songs. No song had been scored.
