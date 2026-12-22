# Agent Handoff Playbook: AI Music Detector Study & `WhyFlagged` Monorepo

> **Context:** This handoff was prepared on **22 Dec 2026** so a new agent session can pick up seamlessly with zero lost context, zero redundant re-runs, and exact architectural continuity.

---

## 1. Repository & Git State Snapshot

- **Workspace root:** `/Users/ng/projects/ai-music-detector-study` (monorepo—keep all study scripts in `src/`, CLI package in `whyflagged/`, and static client-side web app in `web/`).
- **Python environment:** `.venv/bin/python` (Python 3.11, Apple Silicon `arm64`, PyTorch `mps` GPU acceleration). Do **not** run bare `python`; always invoke `.venv/bin/python`.
  - Installed & verified in `.venv`: `torch`, `torchaudio`, `transformers`, `sonics`, `demucs==4.1.0`, `neural-amp-modeler`, `anticipation`, `pedalboard`, `pyloudnorm`, `soxr`, `basic-pitch==0.4.0`, `onnxruntime`, `vocos==0.1.0`, `setuptools<81`.
  - *(Note: `.venv-x86` was only used once to render the Intel-only `Emissary.vst3` conventional guitar clips, which are already cached in `data/amp_raw/conv_*`.)*
- **Git commit history:**
  1. `4a86e37` — *Initial study baseline (22 Dec 2026)* (untouched original study state).
  2. `c02c31b` — *Post-audit fixes: -1 dBFS peak cap, >=140s mixes, 1-7 kHz 27 Hz Fourier envelope, grouped-CV, multiplicity CIs, and Basic Pitch transcription* (**100% complete & verified**; read `AUDIT_AND_ROADMAP.md`, `PROTOCOL.md`, `COMPOSITION_PROTOCOL.md`, and `README.md` for full details).
  3. **Stage A (Layer 2 — Scale- & Drift-Invariant Cepstral/Viterbi & Phase Forensics):**
     - Code written and compiled in `src/`:
       - `src/cepstral.py` — Vectorized ultra-fine comb-grid periodogram (`comb_periodogram`), 4-class physical source attribution (`attribute_spectrum`: `clean_human`, `hardware_hum_clock`, `stem_separator`, `neural_codec_vocoder`), log-frequency matched-filter bank (`fit_cepstral_model`, `cepstral_score_fp` recovering both $P(\text{AI})$ and pitch/varispeed tampering ratio $\hat{\alpha}$), short-window hybrid tracker (`sliding_window_scores`), and dynamic-programming wow/flutter tracker (`viterbi_raw_features`, `fit_viterbi_calibrator`, `viterbi_score`).
       - `src/bench_evasion.py` — 8 real-waveform attacks (`clean`, `varispeed_+1pct`, `varispeed_+3pct`, `varispeed_-4pct`, `pitch_shift_+1st`, `time_stretch_+4pct`, `wow_flutter`, `opus_64k`) across `SONICS` (60 AI + 60 human) and Wideband `EnCodec 48k` (40 + 40).
       - `src/bench_hybrid_attribution.py` — 4-class physical comb attribution across 11 populations + 120 s hybrid human-AI mix bar-level time localization (`45–75 s` EnCodec solo, `45–65 s` MusicGen AI solo, and NAM control insert at `0 LU` and `-6 LU`).
       - `src/bench_vocoders.py` — Causal 24 kHz vocoder architecture boundary test comparing `EnCodec 48k`, `EnCodec 24k (ConvTranspose1d, 12 kbps)`, **`Vocos-EnCodec 24k` (exact same EnCodec RVQ tokens decoded by `Vocos` pure `ISTFT` head, 0 transposed convolutions!)**, and `Vocos-Mel 24k`, evaluated with zero-shot magnitude combs, fitted magnitude CV, and **complex STFT phase / group-delay / 93.75 Hz hop-cyclostationarity forensics**.
       - `src/figures_stage_a.py` — Generates `figures/stage_a_evasion.png`, `figures/stage_a_attribution_hybrid.png`, and `figures/stage_a_vocoders.png`.

---

## 2. First Check Upon Starting Your Session (Verify Stage A Completion)

Before starting Stage B, run this quick status check to see whether Stage A finished and was committed before the previous session's 5-hour quota expired:

```bash
git log -n 4 --oneline && git status -s && ls -lh results/stage_a_*.csv figures/stage_a_*.png results/models/cepstral_*.npz results/models/viterbi_*.npz 2>/dev/null || true
```

- **If `STAGE_A_FORENSICS.md` and a Stage A commit exist:** Stage A finished completely! Read `AUDIT_AND_ROADMAP.md` and `STAGE_A_FORENSICS.md`, then proceed directly to **Section 3 (Stage B)**.
- **If `results/stage_a_*.csv` and `figures/stage_a_*.png` exist on disk but are uncommitted:** Inspect the CSVs and PNGs, write `STAGE_A_FORENSICS.md` summarizing the exact numbers, link it from `README.md`, and commit Stage A to `git` before starting Stage B.
- **If any of the 3 Stage A CSVs (`stage_a_evasion.csv`, `stage_a_attribution.csv`, `stage_a_hybrid_localization.csv`, `stage_a_vocoders.csv`) is missing** (meaning the background job was interrupted mid-run): simply run whichever script didn't finish (`cepstral_codec.npz` and `cepstral_sonics.npz` are already saved in `results/models/`!):
  ```bash
  .venv/bin/python src/bench_evasion.py
  .venv/bin/python src/bench_hybrid_attribution.py
  .venv/bin/python src/bench_vocoders.py
  .venv/bin/python src/figures_stage_a.py
  ```

---

## 3. Stage B Execution Specification (Layer 1: Producer's Neural Toolchain Benchmark)

**Goal:** Expand the paired causal study from "just NAM" to a comprehensive **Producer's Neural Toolchain Forensic Matrix**, answering *which studio AI/DSP tools trigger open AI-music detectors and why*, using our strict paired experimental rules (`material.normalise` with `-1.0 dBFS` linear peak cap, Newcombe paired CIs with Bonferroni family-wise adjustment, and quality-gated detectors).

### 3.1 Four New Paired Studio Toolchain Families to Build & Score (`src/stage_b_toolchain.py`)
1. **Time-Domain RNN/LSTM Guitar Amp Modeling (Non-upsampling complement to NAM WaveNet):**
   - Use open **GuitarML Proteus / AIDA-X** PyTorch LSTM weights (fetchable from GuitarML's public tone library / GitHub JSON `.json` weights—a standard 1-layer LSTM + Linear residual `h, c = lstm(x); y = x + fc(h)` runs directly in pure PyTorch with zero C++ plugin build needed!, or fit a matched LSTM twin on `data/nam_input/input.wav` $\rightarrow$ `target_crunch.wav` in ~60 seconds on `mps` just like `train_nam.py`!) + `M._ir()` cabinet IR on a paired subset (e.g., 120 or 240 `egdb_di` clips & mixes).
   - **Prediction:** Like WaveNet, audio-rate LSTM has zero upsampling layers $\rightarrow$ **0 deconvolution comb spikes, no meaningful flag increase**.
2. **Stem Separation Architecture Comparison (`HTDemucs ConvTranspose1d` vs. `Mel-Band RoFormer` Band-Split `ISTFT`):**
   - On the 49 full-length ($\ge 140\text{ s}$) `MUSDB18-HQ` test songs (`data/musdb`), compare `true_vocals` / `true_novocals` / `true_mix` against:
     - `HTDemucs` (already rendered in `data/final_demucs/`, uses 8 `ConvTranspose1d` layers $\rightarrow$ strong $44100/4^k\text{ Hz}$ peaks).
     - **`Mel-Band RoFormer` or `BS-RoFormer`** (install via `audio-separator` or `bs-roformer` / Hugging Face open weights, which separates directly in band-split STFT + `ISTFT` with **zero time-domain transposed convolutions**!).
   - **Prediction & Producer Takeaway:** Test whether `Mel-Band / BS-RoFormer` eliminates the $44100/4^k\text{ Hz}$ deconvolution peaks that `HTDemucs` injects—giving remix/mastering engineers a concrete, verified workflow recommendation!
3. **AI Vocal Timbre Conversion on 100% Human Singing (`Seed-VC` or `RVC v2` / `OpenVoice v2`):**
   - Take real human `MUSDB` vocal stems (49 songs, `20–50 s` or full `120 s` vocal stems, 100% human composition, lyrics, pitch contour, and phrasing!) and run zero-shot singing voice conversion using an open Hugging Face voice conversion model with a neural vocoder head (e.g., **`Plachta/Seed-VC`** singing-voice model with BigVGAN, or **`myshell-ai/OpenVoiceV2`** / **`RVC`** NSF-HiFiGAN vocoder).
   - Score **both** the isolated converted vocal stem (vs. true human vocal stem) **and** the full human mix (`drums + bass + converted_vocals + guitar` vs. `drums + bass + true_vocals + guitar`!).
   - **Prediction:** Even though songwriting and performance are 100% human, if the VC model uses a `ConvTranspose1d` vocoder (`HiFi-GAN` / `BigVGAN v1`), fakeprint detectors may flag the vocal/mix—exposing a critical nuance between *AI authorship* and *neural vocoder rendering*!
4. **Non-AI Electronic Production "False-Positive Suspects" + In-Context Multitracks:**
   - Test paired deterministic DSP transforms on the 49 `MUSDB` human mixes / FMA human controls that indie electronic/synthwave artists suspect of causing false flags:
     - `vintage_sampler_12bit`: 12-bit uniform quantization + 26.04 kHz zero-order-hold sample-and-hold (classic E-mu SP-1200 / vintage digital synth aliasing).
     - `channel_vocoder`: classic 24-band IIR filterbank carrier-modulator vocoder on human vocals (non-neural!).
     - `hard_clip_master`: over-driven `+6 dB` digital hard-clipping (testing whether aggressive brickwall clipping triggers high-frequency artifact detectors).
   - **In-Context Multitrack Check:** Download a compact open multitrack set with real in-key, in-tempo guitar stems (e.g., **GuitarSet** mic/pickup excerpts from Zenodo, ~30–50 tracks) and re-amp in-context to confirm mix conclusions hold without polytonal medley collisions.

### 3.2 Expanded Detector Panel for Stage B
Score all Stage B paired sets with:
1. `spec_a120` / `spec_g120` & `spec_a5_mean` / `spec_g5_mean` (looping clips $<120\text{ s}$ rather than zero-padding!).
2. `fourier_codec` (`5–16 kHz`) & `fourier_sonics` (`1–7 kHz`).
3. **`cepstral_codec` / `viterbi_codec` & `C.attribute_spectrum`** (our Stage A scale/drift-invariant & source-attributing engine).
4. **Modern 2025–2026 Hugging Face Open Detectors:**
   - **`lofcz/ai-music-detector`** (ONNX fakeprint detector trained up to Suno v4/v5 & Udio v1.5—check its HF repo preprocessing exact sample rate/STFT settings before scoring!).
   - **`AI-Music-Detection/ai_music_detection_large_60s`** (Audio Spectrogram Transformer 60 s model via `transformers.AutoModelForAudioClassification`).
5. Commit Stage B code, `results/stage_b_*.csv`, `figures/stage_b_*.png`, and `STAGE_B_TOOLCHAIN.md` cleanly to `git`.

---

## 4. Stage C Execution Specification (Layer 3: `WhyFlagged` Open CLI + Static Web Analyzer)

**Goal:** Ship a fast, polished, **MIT-licensed and patent-safe** open-source diagnostic tool inside this monorepo (`whyflagged/` Python CLI package + `web/` zero-backend browser app) that artists, labels, and playlist curators can run locally or on GitHub Pages.

### 4.1 Legal & Architectural Guardrails (Important!)
- **Do NOT bundle or redistribute CC BY-NC weights or clone Deezer's patented logistic-regression classifier** in the `whyflagged` commercial-friendly MIT tool.
- Instead, `whyflagged` reports **transparent physical signal-processing measurements** (which are classical acoustics/Fourier math) plus optional plug-in hooks for MIT-licensed open weights (`SONICS SpecTTTra` is MIT-licensed!):
  1. **Format & Framing Traps:**
     - Detects brickwall low-pass transcode cliffs (e.g., `7.3 kHz`, `11 kHz`, `15.5 kHz`, `16.0 kHz` YouTube/MP3/Opus rips) that cause dataset-shortcut false flags.
     - Detects trailing/leading digital silence ratio (warning about the 68–98% zero-padding bug in window-based spectrogram classifiers).
     - Detects `>= 0 dBFS` sample/true-peak clipping and extreme crest-factor / bare-stem spectral sparsity.
  2. **Scale-Invariant Comb Periodogram & Physical Attribution (`cepstral.attribute_spectrum` — Pure Unsupervised DSP!):**
     - Computes the vectorized zero-phase and half-phase (odd-harmonic) comb contrast spectrum $Z(\Delta f)$ across $40\text{–}2500\text{ Hz}$ with **zero trained classifier weights needed**.
     - Visually plots the residual spectrum (`5–16 kHz` and `1–7 kHz`) alongside the comb-spacing periodogram and attributes any detected grid to:
       - *Clean / No Periodic Grid*
       - *Hardware Mains Pickup Hum (`50/60/100/120 Hz`) or USB Clock (`1/2 kHz`)* — reassuring guitarists/hardware synth users!
       - *Stem Separation Residue (`HTDemucs` $4^k$ stride ratio)*
       - *Suspicious Deconvolution / Vocoder Comb* (reporting exact $\widehat{\Delta f}$ in Hz and $z$-score).
  3. **Phase / ISTFT Cyclostationarity & 4-Second Hybrid Timeline:**
     - Plots a bar-by-bar (`4 s` window) comb-prominence & phase-jitter heatmap across the track duration so users immediately see if a single sample loop or vocal chorus carries synthetic artifacts.

### 4.2 Deliverables for Stage C
1. **`whyflagged/` Python CLI (`whyflagged/__init__.py`, `whyflagged/cli.py`, `whyflagged/diagnostics.py`, `whyflagged/report_html.py`):**
   - Add `[project.scripts] whyflagged = "whyflagged.cli:main"` (or runnable via `.venv/bin/python -m whyflagged scan <file_or_dir> --html report.html --json report.json`).
   - Support single-file forensic inspection (`whyflagged scan track.wav --html report.html`) AND paired before/after A/B comparison (`whyflagged compare dry.wav processed.wav`, upgrading `src/pairs.py`!).
   - Include automated `pytest` / smoke tests running `whyflagged` on one clean human track, one EGDB hum guitar clip, one HTDemucs stem, and one EnCodec track.
2. **`web/index.html` (+ `web/forensics.js`, `web/styles.css`):**
   - Standalone, zero-build, zero-backend client-side WebAudio + fast Radix-2 FFT JS/WASM single-page app that opens directly in any browser (or deploys straight to GitHub Pages).
   - Drag-and-drop WAV/MP3/FLAC/OGG $\rightarrow$ decodes locally in browser memory (privacy banner: *"100% local in your browser—zero audio uploaded"*) $\rightarrow$ renders interactive dark/light SVG/Canvas cards for Format Cliffs, Clipping/Loudness, Residual Spectrum, Comb Periodogram Attribution, and 4 s Timeline Heatmap!
3. **Top-level `README.md` polish:** Integrate the complete 3-layer story (Phase 1 NAM study + Stage A Evasion/Attribution/Vocos Forensics + Stage B Producer Toolchain Matrix + Stage C `WhyFlagged` CLI/Web usage) into a clear, high-impact flagship project README and commit cleanly to `git`.

---

## 5. Copy-Paste Starter Prompt for the Next Agent Session

> Read `HANDOFF.md` and `AUDIT_AND_ROADMAP.md` (and `STAGE_A_FORENSICS.md` if present) in `/Users/ng/projects/ai-music-detector-study`. First verify Stage A's completion status per Section 2 of `HANDOFF.md` (committing Stage A docs/results if not yet committed), then execute Stage B (Producer's Neural Toolchain Benchmark) and Stage C (`WhyFlagged` MIT CLI + zero-backend `web/` analyzer) cleanly in this monorepo, documenting and committing each stage atomically.
