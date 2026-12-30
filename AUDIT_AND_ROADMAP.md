# Study Audit, Session Decisions & 3-Layer Roadmap (22 Dec 2026)

This document is the permanent in-repository record of the full technical investigation, code/data audit, empirical fixes, literature synthesis, and strategic roadmap developed during the 22 Dec 2026 research and engineering session.

> **Corrections, 22 Dec 2026, evening.** Section 3 was written before Stage A's results were read. Four of its claims did not hold; [STAGE_A_FORENSICS.md](STAGE_A_FORENSICS.md) has the evidence.
> 1. *"Core algorithmic breakthrough":* the log-frequency method was already published (arXiv 2607.27454, July 2026).
> 2. *"Physical comb source attribution":* the first version called half of all dry human guitar neural. Rewritten.
> 3. *"Localizes 20-30 s AI inserts":* true for whole sections, not for a single stem in a mix.
> 4. *"Patent-safe":* not established. Deezer's two applications were published in June 2026 and nobody here has read the claims.

---

## 1. Study Trajectory: From Initial Idea to Audited Baseline

### 1.1 Origin (`../AI music detector weekend experiment plan.md`)
- **Original product premise:** Test in one weekend whether open AI-music detectors (`SONICS SpecTTTra` and a re-implementation of Deezer's ISMIR 2025 Fourier-peak detector) falsely flag human-made music processed through neural studio tools (**Neural Amp Modeler / NAM**, **ToneX**, **Splice Variations**), to decide whether an artist-facing **"pre-flight checker plugin"** is worth building.
- **Three core questions + stretch goal:**
  1. **Q1 (Solo Guitar):** Does dry human guitar DI (`EGDB`, $n=240$) through a neural amp capture get flagged more often than the same DI through a conventional circuit-modeled amp sim (`Ignite Emissary`)?
  2. **Q2 (Sample Editing):** Do generative `Splice Variations` get flagged more often than their original human samples? *(Untested due to needing a Splice subscription; `src/pairs.py` ready; `MusicGen-small` guitar continuations tested as an open stand-in in Follow-up C.)*
  3. **Q3 (Full Mixes):** Does an otherwise human song (`MUSDB18-HQ` drums + bass + vocals) containing one such stem get flagged as a whole?
  4. **Stretch Goal (Follow-up D):** Can a symbolic MIDI detector separate AI-written guitar continuations (`Anticipatory Music Transformer`, small) from real human continuations (`Lakh MIDI`, held-out hash `f`) once "common" musical patterns are excluded and once parts are played and transcribed back to MIDI?

### 1.2 Methodological Strengths Already Present in the Baseline (`4b47ab5`)
1. **Causal isolation via matched neural twins (`src/train_nam.py`, `src/check_twins.py`):** Rather than comparing Emissary only against tonally different real-amp captures (`rig_clean` Twin Reverb, `rig_crunch` Hiwatt DR103, `rig_high` Orange TH30), NAM A2 WaveNet captures were trained *on the exact Emissary settings* (median error-to-signal ratio `0.15%–0.8%`), isolating the neural network step from EQ/gain differences.
2. **Positive sensitivity check (`codec_encodec` in `src/build.py`):** Passing `conv_crunch` through `EnCodec 48 kHz (24 kbps)` demonstrated that `SpecTTTra` barely reacts to neural-codec solo guitar at all (`0–1%`), whereas Fourier detectors react strongly (`100%` codec-fitted).
3. **Exposing SONICS benchmark shortcuts (`src/check_format.py`, `src/check_padding.py`, `src/night_length.py`):**
   - **Zero-padding trap:** `SONICS` 120 s `SpecTTTra` models flag **68% (`gamma`) to 98% (`alpha`)** of 30 s human songs padded with silence (as the official SONICS demo does), because short songs in SONICS training were predominantly AI and `sonics/layers/feature.py` applies global `MeanStdNorm` over `AmplitudeToDB` mel-spectrograms (so `-top_db` silence shifts the mean/variance of every non-silent frame). Looping short songs instead keeps human false flags at `1–5%` while catching `88–100%` of AI songs.
   - **Low-bitrate MP3 format trap:** SONICS distributes AI tracks as `~35 kbps, 16 kHz mono LAME MP3s`.
4. **Architectural insight (`Follow-up A`):** `NAM A2` is an audio-rate dilated WaveNet with **no transposed convolutions or upsampling layers**, matching Afchar et al.'s (ISMIR 2025) theory that deconvolution upsamplers cause periodic spectral peaks. By contrast, **`HTDemucs` has 8 transposed convolutions** and *does* inject peaks on its exact stride grid ($44100 / 4^k\text{ Hz}$), enabling a purpose-built Fourier classifier to separate HTDemucs vocals from true human vocals in **98% of pairs**.

---

## 2. Seven Audit Discoveries & Verified Fixes Implemented in Commit `e296e8f`

A line-by-line audit of `src/`, `data/fp/*.npz`, `results/*.csv`, and `.venv/.../sonics/` uncovered seven concrete DSP, data, and statistical issues. All seven were fixed, re-run from raw audio, verified, and committed in **`e296e8f`** (preserving the untouched baseline in **`4b47ab5`**):

### Fix 1: The `7.26 kHz` LAME MP3 Low-Pass Cliff & Sub-Vibrato Envelope Window in `fourier_sonics`
- **Root cause found:** In `src/detectors.py`, `to_sonics_format()` encodes at `16 kHz` with `libmp3lame -q:a 4`, which applies a brickwall polyphase low-pass cutoff at **`~7.26 kHz`**. Previously, `BANDS["fourier_sonics"] = (16000, 1000, 8000)` ran across that cliff. At `7.26 kHz`, `sliding_window_view(c, 10)` sampled `-100 dB` stopband bins right after the cliff while `c` was still `-15 dB` before the cliff, plunging the quadratic lower envelope to `floor_db = -45.0` and creating an artificial **`+5.0 dB` spike at `~7.26 kHz` on every human MP3** (pinning per-track `fp.max()` normalization). Simultaneously, 10 bins at `16 kHz` (`N_FFT = 16384`, $\Delta f = 0.98\text{ Hz}$) was only **`9.8 Hz` wide** (versus `26.9 Hz` at `44.1 kHz`), cancelling broader deconvolution peaks, and `fit_fourier.py` used untuned `C = 1.0` across `7,167` bins on $n = 1,318$ rows without grouping 30 s and 120 s excerpts of the same song.
- **Fix applied (`src/detectors.py`, `src/fit_fourier.py`):**
  1. Restricted `BANDS["fourier_sonics"]` to `(16000, 1000, 7000)` (strictly inside the passband below LAME's `7.26 kHz` cliff).
  2. Scaled the lower-envelope sliding-minimum window to a consistent physical **`~27 Hz`** (`win = max(10, round(27.0 / (sr / N_FFT)))` $\rightarrow$ `28` bins at `16 kHz`, `10` bins at `44.1 kHz`).
  3. Added song-grouped 5-fold CV (`GroupKFold(5)`) over `C` in `src/fit_fourier.py`.
- **Empirical impact:**
  - `fourier_sonics` human `MUSDB` control false positives dropped from **14.3% to 2.0%** (`human_fma` from **5.8% to 1.7%**), while 30 s AI recall jumped from **90.0% to 99.3%** (`udio-120s` 30 s recall jumped from **70% to 98%**; grouped CV AUC `0.9983`).
  - Conventional-amp mix false positives dropped from **up to 25.3% down to 3–9%**, resolving Question 3's sole "noisy open detector": at `0 LU`, **all six detectors** now rule out a `+5`-point NAM increase (`95% CI` upper bounds `+2.7%` to `+4.3%`).
  - **Deeper discovery on the SONICS MP3 format shortcut (`results/check_format.csv`):** Previously, `fourier_sonics_nomp3` (fitted over `1–8 kHz` without format matching) flagged **97–100%** of `35 kbps` human MP3s because it learned LAME's `7.26 kHz` cliff. Once restricted inside the shared `1–7 kHz` passband, even the format-unmatched detector flags only **0.8–2.5%** of `35 kbps` human MP3s while keeping **98.7–100% AI recall**!

### Fix 2: Filtering 11 Truncated (`<140 s`) MUSDB Songs That Silently Zero-Padded Mix Backings
- **Root cause found:** `backing()` in `src/material.py` sliced `[20 s : 140 s]` into a zero-initialized `120 s` array (`np.zeros(120 * SR)`). Only 4 `Music Delta` tracks `< 20 s` crashed `pyloudnorm` and were skipped; **11 other tracks between `25.95 s` and `124.78 s`** (`PR - Oh No` at `76.2 s` in `musdb`, plus 10 tracks in `musdb_train` such as `Music Delta - Rockabilly` at `25.95 s`) silently passed with **15 to 114 seconds of pure trailing zeros**—leaving solo guitar playing completely alone for up to 95% of a "full mix" and feeding zero-padded audio into `night_demucs.py`.
- **Fix applied (`src/material.py`, `src/score.py`):** `songs()` now verifies $\ge 140.0\text{ s}$ of actual PCM audio across `drums`, `bass`, and `vocals`, yielding **49 test + 86 train = 135 genuine, unpadded 120 s mixes** (and 49 unpadded Demucs songs).

### Fix 3: Linear `-1.0 dBFS` Peak Ceiling & Silent-Stem `NaN` Guard
- **Root cause found:** `normalise()` scaled linearly to `-14.0 LUFS` with no peak ceiling, leaving `100%` of `di` (max peak `3.22` = `+10.2 dBFS`) and `conv_clean` (`3.74` = `+11.5 dBFS`) above `0 dBFS` (which would violently clip any 16/24-bit export or commercial web upload), and producing `0.0 * inf = NaN` on silent stems (`Skelpolu - Resurrection` `true_vocals`, which crashed `ffmpeg` with exit code 244 in `logs/night_demucs.log`).
- **Fix applied (`src/material.py`):** Linear gain is capped at `-1.0 dBFS` (`0.89125`)—preserving 100% waveform linearity with zero brickwall-limiter harmonic distortion—plus a finite silence guard (`peak < 1e-8` $\rightarrow$ clean zeros). All 2,640 `data/final/*` clips, `codec_encodec`, `final_demucs` (all 294 rows, 0 skips), and `final_gen` were rebuilt and re-scored.

### Fix 4: Proving & Annotating Hardware Mains Hum + USB Clock Combs in `EGDB` Dry DI
- **Root cause found:** The conspicuous periodic vertical spikes across `5–10 kHz` in `Emissary crunch` and `NAM of Emissary crunch` (`figures/fingerprints.png`) originate in **`egdb_di` dry guitar hardware recordings**: exact **odd harmonics of 60 Hz AC mains pickup hum** (`120k + 60 Hz`, e.g., `6060, 6180, 6780, 6900, 7020 Hz`, **91 lines, $z = 9.47, p < 0.005$**) and **2 kHz USB audio interface clock harmonics** (`6, 8, 10 kHz`, **$z = 7.25, p < 0.005$**).
- **Fix applied (`src/check_demucs_peaks.py`, `src/figures.py`):** Added phase-aware grid contrast testing (`phase=60.0` on `step=120.0`) and added `Dry DI` as the top reference panel of `figures/fingerprints.png`.

### Fix 5: Full `spec_g5` Coverage on Mixes, Medleys & Demucs
- **Fix applied (`src/score.py`, `src/analyse.py`, `src/extension.py`, `src/raw_analysis.py`, `src/followups.py`):** Scored `spec_g5` across `mixes`, `mixes_ext`, and `demucs` alongside `spec_a5`, and unified one-pass `_nomp3` scoring.

### Fix 6: Sliding 1,023-Token Context & Real Spotify `basic-pitch` Guitar Transcription in Follow-up D
- **Root cause found:** (1) `6.1%` of MIDI sequences exceeded GPT-2's 1,024-token context (`ev[:1023]`), selectively clipping denser AI continuations (median `94.5` vs `71.0` notes). (2) `composition_confirm.py` only simulated i.i.d. note drops/octave flips rather than testing structured polyphonic transcription errors.
- **Fix applied (`src/night_composition.py`, `src/composition_confirm.py`, `src/figures_composition.py`):**
  1. Implemented sliding 1,023-token window evaluation with 171-event context overlap so 100% of continuation events are scored (confirming single-model likelihood AUCs remain at chance: `0.494` and `0.439`).
  2. Rendered all confirmation pairs to 22.05 kHz plucked-string guitar audio (`Karplus-Strong` with 1/5-string pick-position comb + the study's `4x12 V30` cabinet IR) and transcribed them via **Spotify's ONNX `basic-pitch`** (`basic_pitch` condition). On distinctive new pairs ($n = 66 + 64$), real `basic-pitch` transcription drops **`ratio` (`ll_self - ll_other`, analogous to Binoculars in LLM forensics) from `0.730` as-written down to `0.530` (`0.435–0.624`, chance)** and drops **`outsider` from `0.608` down to `0.526` (`0.454–0.601`, chance)**.

### Fix 7: Multiplicity-Adjusted Simultaneous Equivalence Intervals
- **Fix applied (`src/analyse.py`, `src/extension.py`, `src/raw_analysis.py`):** Added family-wise Bonferroni-adjusted Newcombe intervals (`lo_adj`, `hi_adj` at $\alpha = 0.05 / 3$ across the 3 primary tones) and one-sided 95% non-inferiority bounds (`hi_ni95`, `ni_pass_5pct`, `ni_pass_5pct_adj`).

---

## 3. Strategic Decisions: Why We Chose the Unified 3-Layer Architecture

During our roadmap review, we evaluated five possible research/product directions and made two explicit cuts plus one unifying synthesis:

1. **Directions Cut / Capped:**
   - **Deferred `C2PA` DAW "Proof-of-Human-Session" Plugin:** Cryptographic DAW provenance is an institutional trust-root adoption problem rather than a solo technical bottleneck; without distributor ingestion support (Spotify/Deezer/DistroKid), a custom VST signer gives indie artists low practical leverage today.
   - **Capped Symbolic MIDI Authorship (Follow-up D):** Platforms scan audio rather than MIDI, and the `basic-pitch` result (`AUC 0.53`) settles that performance + polyphonic guitar transcription erases symbolic token traces on short parts.

2. **Chosen High-Yield Strategy — Unified 3-Layer Monorepo (`Stage A -> Stage B -> Stage C`):**
   - **Stage A (Layer 2 — Core Algorithmic Breakthrough, `src/cepstral.py` & `src/bench_*.py`):**
     - *Pitch-, varispeed-, and drift-invariant fakeprint forensics:* Resampling residual spectra onto log-frequency $u = \ln f$ converts any multiplicative pitch/varispeed scaling $f \mapsto \alpha f$ (which breaks fixed-bin Fourier by 94–100%!) into a rigid 1D shift $\delta = \ln \alpha$, solved across all shifts via FFT cross-correlation (recovering exact tampering ratio $\hat{\alpha}$) and across continuous time-varying **tape wow & flutter** via **Viterbi dynamic programming** in `(time, log-frequency shift)` space.
     - *Physical comb source attribution & hybrid localization:* Vectorized ultra-fine comb-grid folding ($>12,000$ log-spaced grids, zero-phase & half-phase) separates **50/60 Hz mains hum & 1/2 kHz USB clock combs** from **HTDemucs $4^k$ stem-separator grids** and **neural codec/vocoder combs**, and localizes 20–30 s AI inserts inside 120 s human mixes.
     - *Non-deconvolutional vocoder boundary:* Causal comparison of `EnCodec 24 kHz (ConvTranspose1d)` vs. **`Vocos` on the exact same EnCodec 24 kHz tokens (pure `ISTFT` head, 0 transposed convolutions)** + complex STFT **phase / group-delay / hop-cyclostationarity forensics**.
   - **Stage B (Layer 1 — Producer's Neural Toolchain Benchmark):**
     - Expand the paired causal benchmark across **four contrasting studio DSP families**: (1) time-domain LSTM amp sims (`AIDA-X` / `GuitarML Proteus`) alongside `NAM WaveNet`; (2) `HTDemucs` (`ConvTranspose1d`) vs. **`Mel-Band RoFormer`** (band-split `ISTFT` stem separator—testing whether RoFormer avoids separator fakeprints); (3) **`Seed-VC` / `RVC v2` AI vocal timbre conversion on 100% human singing** (`NSF-HiFiGAN` / `BigVGAN` upsampling vocoders); (4) **non-AI electronic false-positive suspects** (`12-bit / 26 kHz` vintage sampler aliasing, classic channel vocoder) + **in-context multitracks** (`GuitarSet` / `MedleyDB`), scored across `SpecTTTra`, `Fourier`, `Cepstral/Viterbi`, `lofcz/ai-music-detector` (ONNX), and `AST-60s`.
   - **Stage C (Layer 3 — `WhyFlagged` Open-Source Diagnostic CLI & Zero-Backend Browser App):**
     - Package the calibrated engine into an **MIT-licensed, patent-safe Python CLI (`whyflagged/`)** + **client-side WebAudio/JS/WASM static web analyzer (`web/index.html`)** for GitHub Pages (reporting upload/format cliffs, silence-padding traps, $>0\text{ dBFS}$ clipping, hardware hum vs. separator vs. vocoder comb attribution, and 4-second hybrid timeline heatmaps with zero server uploads).
