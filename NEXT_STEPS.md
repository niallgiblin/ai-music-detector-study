# Decision and next steps

Updated 30 Dec 2026 after Stages J and K, the appeal letter and the [page for musicians](FOR_MUSICIANS.md); before that, 29 Dec 2026 after Stages F to I, and 28 Dec 2026 after completing Stages A–D, two follow-ups to Stage D and the Splice Variation pairs ([README.md](README.md), [STAGE_A_FORENSICS.md](STAGE_A_FORENSICS.md), [STAGE_B_TOOLCHAIN.md](STAGE_B_TOOLCHAIN.md), [whyflagged/README.md](whyflagged/README.md), [STAGE_D_PRODUCER_TOOLS.md](STAGE_D_PRODUCER_TOOLS.md)).

## What the full study + Stages A–D establish

1. **Safe studio tools (human music stays safe across open detectors & `WhyFlagged`):**
   - **Neural guitar amps (WaveNet NAM & LSTM GuitarML/AIDA-X):** No meaningful increase solo or in mixes (`< +4.3` points upper bound; no transposed-convolution upsamplers, `0%` decoder combs).
   - **Automated reference mastering (`Matchering 2.0`) & aggressive `OTT + -8 LUFS` loudness mastering:** No significant increase (`<= +4.1` points upper bound with human reference or OTT; `0%` decoder combs even when tonal-matched to a **Suno v5.5** AI reference track).
2. **Genuine false-flag & attribution hazards for human producers (what [WhyFlagged](whyflagged/README.md) now catches locally):**
   - **Silence padding on short uploads:** Up to `98%` of human songs false-flagged by `120 s` `SpecTTTra` models.
   - **Neural codecs & transposed-convolution vocoders/separators:** Passing a stem through EnCodec (`+15` to `+21` points in mixes), `HTDemucs` (`14-18%` of bare stems flagged by `AST-60s`; `43.07 Hz` comb family), or `BigVGAN` / `Seed-VC` AI voice conversion (`86.13 Hz` comb visible in `51%` of full mixes).
   - **Sustained sawtooth synth chords:** Fool shift-invariant cepstral detectors (`20-67%` false flags), but **not** `WhyFlagged` (`0%` false decoder attributions).
   - **Vocal pitch correction (added 24 Dec 2026):** raises flags on one of nine detectors, the 60 s transformer `AST-60s`. On 135 full mixes: 6.7% flagged untouched, 11.9% after natural tuning, 14.1% after hard Auto-Tune. The same tool with the pitch left alone adds none. WhyFlagged does not check for tuning. Tested with Praat's TD-PSOLA. With the real plugins, gentle Melodyne raises no flags there, and hard Auto-Tune at most a few ([Stage J](STAGE_J_PLUGINS.md)). ([details](STAGE_D_PRODUCER_TOOLS.md#follow-up-on-more-and-longer-songs-24-dec-2026))
   - **Bare stems & low-bitrate `16 kHz` MP3 exports:** Up to `39%` false flags on bare human vocals and `97-100%` on naive band-mismatched Fourier fits.
3. **The 2025–2026 detector arms race ([STAGE_D_PRODUCER_TOOLS.md](STAGE_D_PRODUCER_TOOLS.md)):**
   - Supervised 2024 spectrogram classifiers (`SpecTTTra`) collapse to **`0-18%`** recall on **Suno v4.5, v5 and v5.5**, and empirical Suno/Udio spectral fits (`lofcz`, `fourier_sonics`) drop to **`0-7%`** on uncompressed open-weights **`ACE-Step 3.5B`** WAVs. The drop is real and not a file-format effect: in the same format they still flag `90-95%` of v3.5 and `42-85%` of v4.
   - Frozen, zero-training **`WhyFlagged`** catches **`100%` (`30 / 30`) of `ACE-Step 3.5B` WAVs** (`86.13 Hz` HiFi-GAN grid) and **`92.5-100%` of `48 kHz` Suno v4.5–v5.5** (`200 / 400 Hz` codec grid). On stereo **Udio** (tagged `Udio v1`, 2024), mono downmix saw `0%`, **but a 28 Dec 2026 audit ([AUDIT_2026_12_28.md](AUDIT_2026_12_28.md)) uncovered a strong `46.875 Hz` (`48,000 / 1024`) comb in the stereo side channel (`L - R`) on `39 / 40` (`97.5%`) Udio v1 and `19 / 20` (`95%`) independent Udio v1.5 tracks** (`0 / 49` human stereo controls). Since version 0.2.0 it names Suno's comb: 86 of 90 unseen v4.5–v5.5 songs, and none of 882 human files.

## Next for WhyFlagged (added after Stage E, 28 Dec 2026)

[Stage E](STAGE_E_EXPLAIN.md) showed that WhyFlagged warns about none of the 26 human songs that open detectors flag, and that swapping parts can explain such flags by frequency range and stem.

1. **`whyflagged explain`: done, 28 Dec 2026.** It passed its test on 22 flags, by frequency and by stem.
2. **Inaudible changes: done, 29 Dec 2026** ([Stage F](STAGE_F_INAUDIBLE.md)). Only the Suno/Udio Fourier detector is unstable. `explain` does not use it.
3. **`lofcz` in `explain`: done, 28 Dec 2026.** It passed on its second set of rules, with new songs ([protocol](STAGE_E_PROTOCOL.md)).
4. **A comb rule for ACE-Step 1.5: tried and left out, 29 Dec 2026** ([Stage I](STAGE_I_COMBS.md)). It named 108 of 150 unseen songs, but also 10 of 240 human songs with a held synth chord. A next try needs another idea, such as whether the comb goes on when the music stops, and new songs with held notes.
5. **Decoder combs in human music: partly fixed, 29 Dec 2026** ([Stage I](STAGE_I_COMBS.md)). Time-stretching is one cause and is now named. Three of the four songs from [Stage H](STAGE_H_ELECTRONIC.md) still get the decoder label, and why is not known.
6. **Try `explain` on songs that a distributor really rejected.**
7. **An appeal letter: done, 30 Dec 2026, in 0.5.0** ([how it works](whyflagged/README.md#write-an-appeal)). `whyflagged appeal`, and a button in the browser version. No distributor has seen one yet, so whether it helps is not known. The checklist follows two distributors' help pages and will need checking again when those change.

## Remaining optional tests that require your accounts or hardware

1. **Splice Variations (question 2): done, 28 Dec 2026.** No significant increase on any of nine detectors in 86 pairs ([details](STAGE_D_PRODUCER_TOOLS.md#4-splice-variations-question-2)). Two things are left:
   - **Publishing: the results stay in** (decided 30 Dec 2026, this is an educational project). No Splice audio is in this repository, and no detector was trained on any. Splice has not been asked. Its terms are vague about using sounds as "source" material for AI models.
   - **Settle the SpecTTTra hint (optional).** It needs about 170 new pairs for a 9 in 10 chance. 25 more would give about 1 in 10, so a handful is not worth the credits.
2. **Commercial plugins and rejected songs: all four plugins done, rejected songs open, 30 Dec 2026** ([results](STAGE_J_PLUGINS.md), [protocol](STAGE_J_PROTOCOL.md)). TONEX captures raise no flags on any of nine detectors. Gentle tuning in Melodyne raises none on AST 60 s, where Stage D's open tool did; one other detector is not settled. Three Ozone 12 treatments raise none on any of nine detectors. Hard Auto-Tune was not settled on 134 finished songs (14 flagged on AST 60 s against 9) and is safe on 292 new raw multitracks (4 against 1). No rejected songs have been collected yet.
3. **A commercial detector on human songs: done as far as the free trial went, 30 Dec 2026** ([results](STAGE_K_COMMERCIAL.md), [protocol](STAGE_K_PROTOCOL.md)).
   ACRCloud flagged all 20 known AI songs and none of 42 human ones. The rest of the plan is built and can be sent if a higher limit ever becomes available.
   Only songs that the catalogue *and* their own tag put under CC BY, CC BY-SA or CC0 may be sent. The older rule here allowed only your own tracks. Still never MUSDB18, RawStems, Splice or EGDB.

## Before publishing (30 Dec 2026)

1. **A licence for the study: done, 30 Dec 2026.** MIT for the code, CC BY 4.0 for texts, figures and results ([README](README.md#licence)).
2. **The email address in the commits: replaced, 30 Dec 2026,** by GitHub's private address. That gave every commit a new ID, and the IDs quoted in the documents were updated. Nothing else in the commits changed.
3. **Deezer's patent applications: read, 30 Dec 2026** ([what they claim](whyflagged/README.md#licence-and-patents)).
4. **On GitHub: done, 30 Dec 2026.** The [repository](https://github.com/niallgiblin/ai-music-detector-study) is public, and [the browser version](https://niallgiblin.github.io/ai-music-detector-study/) is on GitHub Pages. A workflow updates it whenever `web/` changes on `main`.
5. **Still open:** publishing `whyflagged` on PyPI.
