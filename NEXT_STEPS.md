# Decision and next steps

Updated 23 Dec 2026 after completing Stages A–D ([README.md](README.md), [STAGE_A_FORENSICS.md](STAGE_A_FORENSICS.md), [STAGE_B_TOOLCHAIN.md](STAGE_B_TOOLCHAIN.md), [whyflagged/README.md](whyflagged/README.md), [STAGE_D_PRODUCER_TOOLS.md](STAGE_D_PRODUCER_TOOLS.md)).

## What the full study + Stages A–D establish

1. **Safe studio tools (human music stays safe across open detectors & `WhyFlagged`):**
   - **Neural guitar amps (WaveNet NAM & LSTM GuitarML/AIDA-X):** No meaningful increase solo or in mixes (`< +4.3` points upper bound; no transposed-convolution upsamplers, `0%` decoder combs).
   - **Automated reference mastering (`Matchering 2.0`) & aggressive `OTT + -8 LUFS` loudness mastering:** No significant increase (`<= +4.1` points upper bound with human reference or OTT; `0%` decoder combs even when tonal-matched to a **Suno v5.5** AI reference track).
   - **Non-neural vocal pitch correction (`Praat TD-PSOLA`, natural Melodyne-style & `0 ms` hard Auto-Tune):** No statistically significant binary increase (`p_holm >= 0.25`) and `0%` false decoder attributions in `WhyFlagged` (`WhyFlagged`'s dominance check rejects all `33%` bare-vocal hard Auto-Tune pitch combs as musical notes).
2. **Genuine false-flag & attribution hazards for human producers (what [WhyFlagged](whyflagged/README.md) now catches locally):**
   - **Silence padding on short uploads:** Up to `98%` of human songs false-flagged by `120 s` `SpecTTTra` models.
   - **Neural codecs & transposed-convolution vocoders/separators:** Passing a stem through EnCodec (`+15` to `+21` points in mixes), `HTDemucs` (`14-18%` of bare stems flagged by `AST-60s`; `86.13 Hz` comb), or `BigVGAN` / `Seed-VC` AI voice conversion (`86.13 Hz` comb visible in `51%` of full mixes).
   - **Sustained sawtooth synth chords:** Fool shift-invariant cepstral detectors (`20-67%` false flags), but **not** `WhyFlagged` (`0%` false decoder attributions).
   - **Bare stems & low-bitrate `16 kHz` MP3 exports:** Up to `39%` false flags on bare human vocals and `97-100%` on naive band-mismatched Fourier fits.
3. **The 2025–2026 detector arms race ([STAGE_D_PRODUCER_TOOLS.md](STAGE_D_PRODUCER_TOOLS.md)):**
   - Supervised 2024 spectrogram classifiers (`SpecTTTra`) collapse to **`0-18%`** recall on **Suno v4.5, v5 and v5.5**, and empirical Suno/Udio spectral fits (`lofcz`, `fourier_sonics`) drop to **`0-7%`** on uncompressed open-weights **`ACE-Step 3.5B`** WAVs.
   - Frozen, zero-training **`WhyFlagged`** catches **`100%` (`30 / 30`) of `ACE-Step 3.5B` WAVs** (`86.13 Hz` HiFi-GAN grid) and **`92.5-100%` of `48 kHz` Suno v4.5–v5.5** (`200 / 400 Hz` codec grid), while non-comb decoders (**modern stereo Udio**, `0%` comb) still require learned audio classifiers (`AST-60s`: `98-100%`).

## Remaining optional tests that require your accounts or hardware

1. **Splice Variations (Question 2 — ready drop-in folder):**
   Download ~30–75 `(original, variation)` sample pairs from Splice into the pre-created folders:
   - `data/splice/original/<name>.wav`
   - `data/splice/variation/<name>.wav` (same filename, same stem, or `<stem>_variation.wav`)
   Then run:
   ```bash
   .venv/bin/python src/pairs.py data/splice/original data/splice/variation
   ```
   This automatically scores all **9 study detectors + `WhyFlagged`** both **solo** and **`-6 LU` inside 30 s human MUSDB mixes**, outputting `results/scores_pairs.csv` and `results/summary_pairs.csv`.
2. **Commercial VST3/AU renders (optional):**
   If you later install commercial **iZotope Ozone**, **Celemony Melodyne**, **Antares Auto-Tune**, or **IK ToneX**, render 30+ before/after pairs and pass the two folders directly to `src/pairs.py` (or `python -m whyflagged compare before.wav after.wav`) to verify they match our open `Matchering` / `OTT` / `TD-PSOLA` / `NAM` findings.
3. **Commercial distributor detector spot-check (optional):**
   Submit a handful of your *own* original tracks (never third-party dataset audio) with and without specific neural steps to a commercial detector API (e.g. IRCAM Amplify or ACRCloud) to test whether private classifiers mirror the open detectors studied here.
