# Stage B protocol: which studio tools get human music flagged?

Written 22 Dec 2026, before any Stage B audio was rendered or scored. Later changes are listed at the bottom with their reason.

## Question

Take music that is human in every note. Pass one part of it through a common studio tool. Do open AI-music detectors flag it more often than the same music without that tool?

## Material

Every comparison is paired: same performance, one step different. Loudness and peak rules are those of the main study (-14 LUFS, -1 dBFS cap).

| Set | Items | Control | Tested |
| --- | --- | --- | --- |
| `lstm` | 240 EGDB clips, three tones | Emissary | LSTM capture of the same setting (GuitarML / AIDA-X type: one LSTM layer plus a linear layer) |
| `lstm_mix` | 135 MUSDB songs, 0 LU | Emissary crunch in the mix | the LSTM crunch copy in the mix |
| `sep` | 49 MUSDB test songs, 120 s | true vocals, true backing | the same from HTDemucs, and from Mel-Band RoFormer |
| `voice` | 49 songs, the 30 s with most singing | true vocals, alone and in the mix | (a) the same vocal through BigVGAN only; (b) Seed-VC singing conversion to another singer from the set |
| `dsp` | 135 MUSDB songs, 120 s | untouched mix | 12-bit / 26.04 kHz sampler; 24-band channel vocoder on the vocal; +6 dB hard clipping; a held sawtooth chord added at -9 LU |
| `gset` | 60 GuitarSet pairs, comping plus solo in the same key and tempo | both through Emissary | solo through the NAM copy; solo through the LSTM copy |

**Why BigVGAN alone:** voice conversion changes the singer *and* renders through a vocoder. Rendering the untouched vocal through the same vocoder isolates the second step.
**Why the held chord:** Stage A found that held synth notes leave regular combs in human songs. This tests whether that is enough to be flagged.
**No guitar in the `voice` mixes.** The plan had one. It would come from an unrelated song and add nothing to the comparison.

## Detectors

The six of the main study, plus `cepstral_codec` and the comb attribution from Stage A, plus two published models:

- `lofcz`: `lofcz/ai-music-detector`, logistic regression on a 1-8 kHz residual at 16 kHz, trained on SONICS, FMA and private songs.
- `ast60`: `AI-Music-Detection/ai_music_detection_large_60s`, a 60 s spectrogram transformer.

Clips shorter than a model's window are looped, never padded. `spec_*` and `fourier_sonics` get the SONICS MP3 format, as before. `lofcz` and `ast60` get full-quality audio, resampled to 16 kHz.

**Gate, unchanged:** at least 80% of AI controls and at most 10% of human controls flagged at 0.5, separately at 120 s and 30 s. A detector that fails is reported and not used for conclusions.

## Predictions

1. **LSTM amp:** no increase. It runs at audio rate and has no upsampling layer.
2. **RoFormer:** no peaks on the 44100/4^k grid, unlike HTDemucs. But Stage A suggests an inverse-transform decoder leaves its own trace, so a detector *fitted* on RoFormer stems should still
   rank at least 80% of pairs correctly. Existing detectors flag neither.
3. **BigVGAN and Seed-VC:** both leave the 86.13 Hz family on the bare vocal. Fourier detectors react to the bare vocal more than to the mix. BigVGAN alone does as much as full conversion.
4. **DSP:** no increase from any of the four on detectors that pass the gate. The held chord is reported as "unidentified" or "none" by the attribution, not as a decoder.
5. **`lofcz` reads the MP3 format.** Its band crosses the 7.26 kHz cut-off of the SONICS files. Prediction: human songs that pass at full quality get flagged after the 16 kHz, 35 kbps MP3 step, at least 50% of them.

## Analysis

- Paired difference in flag rate at 0.5 with a Newcombe 95% interval; exact McNemar, Holm-corrected within each set and detector.
- "No meaningful increase" needs an upper bound below +5 points. **Sets of 49 or 60 cannot show that** (best possible bound: about +7 or +6), so there the claim is limited to
  "a large effect is excluded", with the bound given.
- Purpose-built detectors (prediction 2) use the main study's method: 5-fold cross-validation with all versions of a song in one fold, share of pairs ranked correctly, bootstrap interval.

## Later changes

- **22 Dec, before scoring anything:** the `sep` set uses 30 s per song instead of 120 s, the same window as `voice`. RoFormer needed 291 s for one full song on this machine (GPU shared with
  another job), about four hours for the set. HTDemucs stems and true stems are cut to the same window. The 30 s gate applies.
- **22 Dec, while rendering, before scoring the set concerned:**
  - LSTM copies: target delayed by 4 samples, so the network sees slightly ahead; the clean and high-gain copies start from the trained crunch copy. Renders are shifted back.
  - `gset`: the NAM copy runs through the official Python package, not the C++ renderer. Both agree to better than 120 dB below the signal.
  - Seed-VC: 10 diffusion steps and a 10 s reference, for speed and to keep each 30 s piece whole.
  - RoFormer: windows overlap by 25%. The two songs already done with 50% were rendered again.
  - `lofcz`: features recomputed with my own code from the repository's published settings.
  - `ast60`: gate measured on every second control. It passed at both lengths. Then half precision (same scores to 5 decimals on 8 clips), and a subset for time: every second song in `dsp` and `lstm_mix`, every fourth clip in `lstm`, all of the rest.
- **22 Dec, after seeing the `dsp` result:** added `check_held_notes`, with new random chords at three levels, because one fixed chord flagged 67% of songs on `cepstral_codec`. It is exploratory.
- **22 Dec, after seeing the `sep` and `voice` results:** added `check_separator_ast` (does the `ast60` hit on HTDemucs backing repeat on 86 new songs?) and `check_seedvc_steps` (is Seed-VC's comb caused by the 10 steps?).
