# Stage K protocol: a commercial detector on human songs

Written 30 Dec 2026, before an account existed and before any file was sent. Later changes are dated at the bottom with their reason.

## Why

Every result so far comes from open detectors. Distributors use private ones. Asking musicians for rejected songs is slow and gives single cases. This stage turns it around: songs that are certainly human go through a commercial detector, so every flag is a false one.

The detector is ACRCloud's AI Music Detection. It has a 14-day trial with API access, and [its documentation](https://docs.acrcloud.com/faq/ai-music-detection) states a false-positive rate of **0.08%** on its own test set.

## Questions

1. **Main:** how often does it flag human songs, and does that fit the 0.08% it claims?
2. Is human electronic music flagged more often than other human music?
3. Do a neural codec, stem separation or a YouTube-quality copy get a human song flagged?
4. What do WhyFlagged and the nine open detectors say about the songs it flags?
5. What does it say about the human releases that were publicly reported as wrongly flagged?

## Which audio may be sent

`NEXT_STEPS.md` used to say: only your own tracks, never audio from a dataset. The user relaxed this on 30 Dec 2026 to songs whose licence allows anyone to share and change them:

- Creative Commons BY and BY-SA, and CC0. The Free Music Archive's catalogue **and** the song's own tag must both say so, because they often disagree: of the 85 songs first chosen by the catalogue alone, 41 had another licence in their tag, mostly NonCommercial or NoDerivatives. A song without a licence link in its tag is left out too.
- No "public domain" entries, because that label is often wrong for recordings.
- Nothing from MUSDB18, RawStems, Splice or EGDB is sent.
- Every song is credited in `results/stage_k/files.csv`, with artist, title, licence and page.

ACRCloud's [terms](https://www.acrcloud.com/terms/), read on 30 Dec 2026, say that uploads aren't used for training or benchmarking and that files in File Scanning are deleted after 7 days. They forbid several accounts for a longer trial. I found nothing in them against publishing test results.

## Files

`src/stage_k.py` chooses, builds, sends and analyses. Files are sent in this order, most important first, in case a limit ends the run early:

| Order | Set | Files | What |
| --- | --- | ---: | --- |
| 1 | `control` | 40 | Suno v5 and v5.5 songs, 20 each, from a CC BY collection. Known AI |
| 2 | `human` | 300 | Free Music Archive songs, one per artist, all online by March 2017. Every artist that qualifies as `electronic` or `other`, the two groups of Stage H, and the rest from genres `between` them, such as hip-hop, ambient and downtempo. Noise, field recordings, sound art and speech are left out |
| 3 | `case` | 14 | Released songs, looked up by ISRC code. No audio is sent |
| 4 | `stems`, `codec`, `youtube` | 3 x 100 | 50 electronic and 50 other songs of the `human` set, processed |

- **Excerpt:** the first 120 s. For `control` and `human` the MP3 frames are copied, not encoded again. Tags are removed, and file names say nothing about the content.
- **Songs:** at least 192 kbps and 125 s to 8 min long. Songs that are already on this Mac from Stages E, H and I come first, then others in random order. Songs that were used to fit this study's own detectors are left out. A song that can't be fetched is replaced by the next one on the list.
- **`stems`:** separated with HTDemucs and added together again, nothing else changed.
- **`codec`:** through EnCodec at 48 kHz, stereo, 24 kbps.
- **`youtube`:** through AAC at 128 kbps.
- The three are saved as 16-bit FLAC. If a peak goes over full scale, that file is turned down just enough.
- **Cases:** Zao, *Pillars* (4 songs, [flagged by TuneCore](https://lambgoat.com/news/52867/zao-flagged-by-tunecore-for-using-generative-ai-delaying-new-release/)), and Twice a Man, *Music for Girls* (10 songs from 1982; ["In My Mind" was among those reported](https://vozmi.app/blog/ai-music-detector-false-positives)).

## Rules

**What counts as flagged:** the detector's own verdict `ai_generated` (50% or more) for the whole file, the entry it calls `original`. Its verdicts on separated vocals, accompaniment and single segments are reported next to it, but decide nothing. If a file gives an error, it's sent once more, then left out and counted.

**Gate:** at least 36 of the 40 `control` songs must be flagged. Otherwise nothing else is sent until the reason is found.

| Test | Method | Verdict |
| --- | --- | --- |
| 1. False-positive rate (**main**) | share of `human` flagged, exact 95% interval; one-sided exact binomial test against 0.08% | "higher than claimed" if p < 0.05, which takes 2 flags in 300. Otherwise "fits the claim" |
| 2. `electronic` against `other` | difference with Newcombe's 95% interval, Fisher's exact test | "flagged more" if p < 0.05 and higher; "no meaningful difference" if the interval ends below +5 points; otherwise "not settled" |
| 3. `stems`, `codec`, `youtube` against the same songs untouched | exact McNemar, Newcombe's paired interval, Holm over the three | as in Stage J: "raises flags", "safe" (interval ends below +5 points) or "not settled" |

With 100 pairs, "safe" needs a set in which no song gains a flag. One that does leaves the interval just above the limit, at +5.4 points.

**Question 4** is descriptive. The nine open detectors and WhyFlagged score exactly the files that are sent. For every flagged human song, `whyflagged explain` also runs, and again for one unflagged song of the same kind, chosen at random. What it says about both is listed side by side.

**Question 5** is descriptive too. These are few songs, chosen because they were reported, and a released copy may differ from the file that was rejected.

**If the quota runs out early,** the sets are analysed as far as they got. The order within each set is random, so a part of a set is still a fair sample. The number of songs is reported.

## Small version, if the trial limit isn't raised

It fits the free trial: 2 containers of 60 files, 59 s each. ACRCloud [says](https://www.acrcloud.com/ai-music-detector/) that the first 60 seconds usually decide.

- The first 20 `control` and the first 100 `human` songs in the order of the full plan, so nothing is chosen by hand.
- **Gate:** at least 18 of the 20.
- **Test 1** stays the main test, with the same rule: 2 flags in 100 contradict the claim of 0.08% (p = 0.003), 1 does not (p = 0.08). With no flags, the true rate can still be up to 3.6%, so the result can't confirm the claim.
- **Test 2** is only described, because 26 electronic songs are too few. Questions 3 and 5 are dropped. Question 4 stays.
- If the limit is raised later, the full plan runs as written. The results of the small version are then reported next to it and never added to it, because the songs are the same.
- **Prediction:** the gate passes, and 0 or 1 of the 100 human songs is flagged.

## Predictions

1. The gate passes, with at least 39 of 40.
2. 0 to 3 of the 300 human songs are flagged, so the claim isn't contradicted.
3. No difference between electronic and other music can be shown.
4. `codec` raises flags. `stems` and `youtube` are safe.
5. At most 2 of the 14 reported songs are flagged.

## What this can't show

- **It may look better here than in real life.** The Free Music Archive is a widely used research collection. ACRCloud doesn't say what it trained on. If these songs were part of it, the false-positive rate comes out too low.
- One company's detector, in one version. The version is recorded with every result. We don't know which distributors use it.
- 120 s of each song, where a distributor gets all of it.
- Older human music, mostly by independent artists. Nothing here was made with current production tools.

## Sending and privacy

- The account and its access token belong to the user. The token is kept in the macOS keychain, never in the project, a log or the chat.
- Nothing is sent without the user's yes. The answers are saved in `results/stage_k/`, without the account number. When all answers are in, the files can be deleted from the account at once.

## Changes

- **30 Dec 2026, a few hours after the first version, before the songs were final and before anything was sent:**
  - The song's own tag must confirm the licence. That left 79 electronic and 118 other artists instead of 135 and 165, so the group `between` was added to keep 300 songs. With these numbers, test 2 can only end in "no meaningful difference" if no electronic song is flagged, or if others are flagged as well.
  - 100 pairs instead of 80 for the processed versions. A dry run with made-up answers showed that with 80, a single song that is already flagged untouched makes "safe" impossible.
  - The final 300 human songs are 79 `electronic`, 111 `other` and 110 `between`. The Zombie Dandies and JBlanked had two songs each, because the catalogue lists them under two numbers. The second song of each was replaced. 13 of the 315 songs on the list were too short once fetched, mostly because a large cover picture used up the 6 MB that are fetched per song. The next ones on the list took their place.
  - Audio separation stays switched off in the container. It would add verdicts on vocals and accompaniment, but after the trial it costs several times as much, and it may use up the trial's limit faster. Those verdicts were only going to be reported, not to decide anything.
  - The trial turned out to allow 2 containers of 1 hour each, against the 22 hours of this plan. Paying would come to about 4.40 dollars, but a card needs at least 50 dollars of credit, so the user chose to run the small version below at once, without waiting for a higher trial limit. The script refuses to send more than the planned hours, or to a container with other engines or options switched on.
  - The small version was added, with its rules and prediction.
- **30 Dec 2026, after the first files were sent:** the trial's hour is for the whole account, not for each container, as was assumed above. ACRCloud refused the 63rd file of the small version. The 20 `control` songs and the first 42 `human` songs got through and were all answered. As planned for this case, they are analysed as they are. The other 58 can only follow if ACRCloud raises the limit. Nothing is deleted from the account to make room, because the terms forbid getting around quotas.
