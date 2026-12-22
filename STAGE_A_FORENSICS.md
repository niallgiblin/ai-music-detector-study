# Stage A: can the detector be fooled, and can it say why it flagged something?

22 Dec 2026. Exploratory: nothing here was fixed in advance, and the controls in the last section were added after the first results looked wrong.
Baseline study: [README.md](README.md). Rules: [PROTOCOL.md](PROTOCOL.md).

## Answers

| Question | Answer |
| --- | --- |
| Do speed and pitch changes defeat the Fourier detector? | **Yes.** At 5% human false flags it catches 10-17% of Suno/Udio songs after a 1-4% speed change or a semitone shift, against 100% untouched. |
| Does a shift-invariant version fix that? | **Yes for speed and pitch** (82-97% caught), at a small cost on untouched songs (95%). **No for tape wow and flutter** (13%). |
| Does tracking the drift fix wow and flutter? | **Partly:** 55% of Suno/Udio songs, 65% of EnCodec ones. It flags 13% of untouched human songs at its own threshold, so it fails the study's 10% gate. |
| Can the comb's spacing say what made it? | **Only for decoders already known.** The first version called 51% of dry human guitar "neural". The rewrite calls 0-2.5% of held-out human audio a decoder. |
| Can it find a 30 s coded *section* in a song? | **Yes**, AUC 1.00 when the whole mix went through the codec. |
| Can it find a 30 s coded *stem* in a human mix? | **No.** AUC 0.48-0.57 for a guitar, which is chance or close to it. |
| Does a decoder without transposed convolutions leave no trace? | **It leaves a different one.** Vocos has a weaker comb, but a detector fitted on it separates it from human songs at AUC 0.996. |

## 1. Evasion

![Evasion](figures/stage_a_evasion.png)

Resampling the residual spectrum onto a log-frequency axis turns a speed change into a sideways shift, which a cross-correlation can search. The best shift also gives
the speed change itself: the median estimate was within 0.0001 of the true factor in every speed test.

- **This idea is not new.** Deezer and Centrale Lyon published it in July 2026 ([arXiv 2607.27454](https://arxiv.org/abs/2607.27454), ISMIR 2026): log-frequency axis,
  cross-correlation, maximum over shifts, and the speed estimate. This version was written without knowing of it. It counts as an independent replication, not a discovery.
  What that paper does not cover is drift that changes within the song, which is where both versions fail and the tracker helps a little.
- **SpecTTTra fails differently.** It ignores wow and flutter (100% caught) but loses most songs at a 4% slowdown.
- **Small samples.** 60 + 60 and 40 + 40 songs, and the 5% threshold rests on two or three human songs. Differences under about 15 points mean little.

## 2. What left the comb

![Attribution and localisation](figures/stage_a_attribution_hybrid.png)

**The first version was wrong on human audio.** It searched 12,000 spacings, took the strongest, and called it neural unless it sat on a short list of hum frequencies.
Share of human items it called a neural decoder: FMA songs 18%, MUSDB mixes 8%, dry guitar 51%, conventional amp 57%, NAM 59%. Two causes:

- **Hum is a family, not a frequency.** Dry guitar "hits" sat at 180, 300, 420 and 540 Hz, all multiples of 60.
- **Held synth notes are perfect combs.** Human FMA songs peaked at 277.18 Hz (C#4), 73.42 Hz (D2), 77.77 Hz (D#2). Electronic music does this all the time.

**The rewrite ([src/attribution.py](src/attribution.py))** tests only the spacings that known decoders must leave, checks whether hum could reach the same teeth, and calls everything
else "unidentified". Thresholds came from FMA train songs and odd-numbered guitar clips. On the held-out rest:

| Held-out audio | n | Called a decoder: first version | Rewrite |
| --- | ---: | ---: | ---: |
| FMA human songs | 120 | 18% | 1.7% |
| MUSDB human mixes | 49 | 8% | 0% |
| Dry guitar | 240 / 120 | 52% | 2.5% |
| NAM copy, crunch | 240 / 120 | 59% | 1.7% |
| FMA through EnCodec | 120 | 89% | 74% |
| Guitar through EnCodec | 240 / 120 | 100% | 98% |
| HTDemucs vocals | 49 | 82% | 90% |
| HTDemucs backing | 49 | 27% | 37% |

("Called a decoder" adds the separator and codec classes. The first version is shown on all guitar clips, the rewrite on the even-numbered half.)

- **Correction from Stage B: a held chord can still fool this rewrite.** With one sawtooth chord held through 135 MUSDB songs, it called 106 of them "44.1 kHz upsampler". Enough of its overtones
  fall near that grid to pass the test. The human songs above did not show the problem. [WhyFlagged](whyflagged/README.md) adds one more condition, that a decoder's
  comb must also be the strongest in the file or close to it, and called 0 of 120 fresh songs with random chords a decoder. `src/attribution.py` stays as it was, because the Stage B protocol had fixed it.
- **It misses a quarter of coded songs.** "No comb found" is not evidence that a song is human.
- **"Stem separator" was too specific.** HTDemucs steps by powers of two at 44.1 kHz. So do other 44.1 kHz decoders, such as DAC. The class is now "44.1 kHz power-of-two upsampler".
- MusicGen reads as mains hum 38% of the time: its 50 Hz frame rate is also a mains frequency.

**Finding the coded part.** The first test put a coded guitar into a full mix and found nothing. On its own that could mean a broken tracker, so I added two easier cases. With the whole mix
coded for 30 s, the same tracker is almost perfect. The guitar is what disappears: a cabinet passes little above 5 kHz, and the drums cover the rest.
On bare guitar the tracker also flags 31% of the human windows, so it should not be used on stems.

## 3. Decoders without transposed convolutions

![Vocoders](figures/stage_a_vocoders.png)

Vocos decodes the *same* EnCodec tokens with an inverse Fourier transform instead of transposed convolutions.

- **The comb gets weaker, not absent.** With nothing fitted, comb strength separates it from human songs at AUC 0.71, against 0.89 for EnCodec 24 kHz. What is left sits at multiples of the frame rate:
  75 Hz for the EnCodec-token version and 93.75 Hz for the mel version, which are exactly 24000/320 and 24000/256.
- **Fitted detectors see both equally well** (0.996 and 0.998 on magnitude).
- **Phase says more about Vocos (0.96) than about EnCodec (0.83).**
- **A detector knows its own decoder best.** Fitted on Vocos, it flags 27% of EnCodec songs, at 5% false flags.

## 4. Checks on these results

| Worry | Test | Outcome |
| --- | --- | --- |
| AI songs had been through one more low-bitrate MP3 than the human ones | Give the human songs the extra pass ([table](results/check_stage_a_generations.csv)) | Fourier and shift-invariant results hold. One figure was an artefact: SpecTTTra at -4% speed goes from AUC 0.20 to 0.55. It still catches only 5%. |
| The fitted vocoder tests might react to any lossy processing | Show them human songs after MP3, Opus, AAC and a resampler, all cut to the same upper edge ([table](results/check_stage_a_codecs.csv)) | 0-10% flagged, against 5% for untouched songs. They do read the vocoder. |
| The drift tracker was calibrated on the same wobble it was tested on | Two other wobbles ([table](results/check_stage_a_wobble.csv)) | Holds: AUC 0.80 and 0.86, against 0.83. |
| The tracker may simply not work | Whole mix and bare guitar through the codec ([table](results/check_stage_a_ceiling.csv)) | It works on sections, not on buried stems. |

## What this means for the next stages

- **WhyFlagged must not say "neural" because a comb exists.** It can name the known families, name hum, and otherwise say "a regular comb, possibly a held note".
- **The timeline can show coded sections.** It must say that it often misses a single stem. (Stage B later found one that shows: half of the Seed-VC vocals in a full mix.)
- **"Patent-safe" was never established.** Deezer says its two applications were published by the EU and US offices in June 2026
  ([newsroom](https://newsroom-deezer.com/2026/07/ai-music-exceeds-50-percent-daily-uploads-deezer/)). I have not found or read the claims. Someone should, before anything built on this residual is sold.

## Reproduce

```bash
.venv/bin/python src/cepstral.py                     # fits the two shift-invariant models
.venv/bin/python src/bench_evasion.py                # about 30 min
.venv/bin/python src/bench_hybrid_attribution.py     # about 10 min; writes the first attribution
.venv/bin/python src/bench_vocoders.py               # about 6 min
.venv/bin/python src/attribution.py                  # the rewrite, a few seconds
for c in human_24k encodec_24k vocos_encodec_24k vocos_mel_24k; do .venv/bin/python src/vocoder_audio.py $c & done; wait
for p in generations codecs ceiling wobble; do .venv/bin/python src/check_stage_a.py $p; done
.venv/bin/python src/figures_stage_a.py
```
