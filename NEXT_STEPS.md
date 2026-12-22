# Decision and next steps

Written 22 Dec 2026. Results and evidence are in [README.md](README.md).

## Should you build the pre-flight plugin?

**Not around neural amps.** NAM did not get human guitar or human mixes flagged in any way that would matter to a user.

**The broader idea is still open**, with a different list of checks. What did trigger false flags here:

| Check | Evidence | Could a plugin fix it? |
| --- | --- | --- |
| Short clip padded with silence | up to 98% of human songs flagged | Yes: warn, or loop instead of padding |
| Stem that went through a neural codec | Fourier detectors: 100% of solo clips (codec-fitted), 12-25 points more mixes | Warn only |
| Stem separation (HTDemucs) | leaves clear peaks; not flagged today, but a detector fitted on it gets 98% of vocal pairs right | Warn only |
| Bare stem scanned instead of the song | 39% of real vocals flagged by one model | Yes: scan the full mix |
| Low-bitrate 16 kHz MP3 | 97-100% flagged by a detector trained without matching formats | Yes: check the export |

**Two reasons for caution before building**
1. All of this is on open detectors. Distributors use private ones, and nothing here shows they fail the same way.
2. Deezer's Fourier method is non-commercial (CC BY-NC) with two patent applications. Get legal advice before shipping anything based on it.

**Cheapest next test:** send a few human tracks that these detectors flag, and a few they pass, to one commercial detector. If its false flags have the same causes, the plugin has a case.
Use tracks you own. The files in this study are not licensed for upload.

## What needs you

1. **Splice pairs (question 2).** The most valuable missing piece. About 30 originals, each with a Variation, same file name in both folders:
   `data/splice/original/` and `data/splice/variation/`. Then run `.venv/bin/python src/pairs.py data/splice/original data/splice/variation`.
   30 pairs show a large effect. Ruling out a small one takes at least 75.
2. **Your own DI takes (optional).** Around 20, as `data/egdb_di/1001.wav` onwards, then re-render. Tests whether the result holds for your playing and pickups.
3. **ToneX (optional).** Needs its app. It is a different neural model, so the NAM result may not carry over.

**Not worth your time: playing the AI-written guitar parts.** This was the plan's stretch goal, and the MIDI-only pre-check argues against it. After simulated playing and transcription the
signal is too faint (AUC about 0.56-0.60). A test with 20 AI and 20 human parts, as planned, would detect an effect that small only 10-20% of the time.
The simulation uses error levels I assumed. See README, follow-up D.

## Housekeeping

- `data/` takes about 44 GB. `data/final*`, `data/amp_raw` and the song folders can be rebuilt from the scripts. Keep `data/fp` (about 0.9 GB) and `data/nam_models`: they are the slow parts to remake.
- Nothing is committed: the folder is not a git repository yet. `.gitignore` already excludes audio, environments and logs.
