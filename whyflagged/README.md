# WhyFlagged

Your song was called AI and it isn't? This tool looks for things in the file that make AI-music detectors go wrong, and explains each one.
**It gives no AI score.** It comes out of [a study of open detectors](../README.md).

- **In the browser:** open [`web/index.html`](../web/index.html) and drop files in. Nothing is uploaded, and it works offline.
- **On the command line:** `pip install ./whyflagged` (needs only numpy, scipy and soundfile; ffmpeg for formats like M4A).

```bash
whyflagged scan song.wav                                   # findings in the terminal
whyflagged scan my_album/ --html report.html --json report.json
whyflagged compare dry.wav processed.wav --html diff.html  # what did this plugin add?
```

Inside this repository it also runs without installing: `.venv/bin/python -m whyflagged scan song.wav`.

## What it checks

| Check | Why it matters |
| --- | --- |
| Highs cut off by an encoder | A detector trained without matched formats learned to read the file format, not the music |
| Silence, and files under two minutes | Some detectors fill short files with silence, which got most human songs flagged in the study |
| Regular combs in the highs | Neural decoders and stem separators leave evenly spaced peaks. So do mains hum and held synth notes, so the tool tells them apart where it can |
| Where in the song a decoder comb shows up | Finds a section, loop or sample that went through a decoder |
| Loudness, peaks, clipping | Mostly sound-quality notes |

## How far to trust the comb test

**It rarely accuses human audio, and it misses a lot.** Share of files where it reported a neural decoder:

| Human audio | Files | Reported |
| --- | --- | --- |
| FMA songs | 120 | 0% |
| Other FMA songs with a random held synth chord added | 120 | 0% |
| MUSDB mixes | 49 | 0% |
| MUSDB mixes saved as 48 kHz MP3 | 135 | 0% |
| MUSDB vocals (one was too quiet in the highs to test) | 49 | 0% |
| Guitar: dry, amp plugin, NAM captures (60 each) | 240 | 0% |

| Audio that went through a decoder | Files | Named correctly |
| --- | --- | --- |
| Songs through EnCodec 48 kHz | 30 | 77% |
| Songs through EnCodec 24 kHz | 60 | 33% |
| Guitar through EnCodec 48 kHz | 60 | 80% |
| Vocals separated by HTDemucs | 49 | 90% |
| Backing tracks separated by HTDemucs | 49 | 43% |
| Vocals through the BigVGAN vocoder | 49 | 51% |
| Vocals converted to another singer by Seed-VC | 49 | 98% |
| Full mix with a Seed-VC vocal | 49 | 51% |
| Full mix with a BigVGAN vocal | 49 | 0% |
| ACE-Step songs | 30 | 100% |
| Suno v4.5 to v5.5 songs | 90 | 96% |
| Suno v4 songs | 33 | 88% |
| Suno v3 and v3.5 songs | 47 | 91% |

**Suno (since 0.2.0):** its songs leave a 200 Hz comb. I chose the rule on 120 other Suno songs. None of the 882 human files in the validation got this label.
The 200 Hz spacing is measured, since Suno does not publish its model. One guitar loop from a commercial sample library also carries a 200 Hz comb, and I could not find out why. So the tool names the likeness, not the source.
**Udio:** nothing found in 40 songs. Its decoder leaves no comb that this test can see.

For BigVGAN I added its 86.13 Hz spacing after looking at these same vocals, so expect a little less on others. The Seed-VC files played no part in the tuning, but were made with a fast setting that makes the comb stronger; expect fewer hits in mixes.
Stems from Mel-Band RoFormer, a separator without upsampling layers, have no known comb: it reported none in 98 files.

**Coded sections:** it found 12 of 16 songs' 30 s EnCodec section, usually within 4 s at each end, and reported a section in none of 70 human songs.
Tables: [rates](../results/whyflagged_validation.csv), [files](../results/whyflagged_validation_items.csv), [sections](../results/whyflagged_sections.csv). Script: [src/check_whyflagged.py](../src/check_whyflagged.py).

- **A decoder comb is not proof of AI.** Human guitar through a neural codec, or a human vocal pulled from a mix by a stem separator, carries the same marks.
- **No comb is not proof of a human.** See the misses above. It also named nothing in 86 Splice Variations, which are made by AI. A 1% speed change is enough to hide a decoder.
- **One processed stem in a full mix is hit and miss.** It found half of the Seed-VC vocals and none of the BigVGAN ones. In an earlier test, a guitar that had been through EnCodec stayed hidden.
- **It knows a few decoder families only,** and it says "unidentified" for the rest.
- **It does not explain most ordinary false flags.** Open detectors flagged 26 of 195 human songs in the study. This tool had a warning for none of them ([Stage E](../STAGE_E_EXPLAIN.md)).
- **It says nothing about any company's detector.** Only open ones were tested.

## Optional second opinion

`whyflagged scan song.wav --sonics` also runs the open SpecTTTra models from [SONICS](https://github.com/awsaf49/sonics) (MIT). They are not included; install the package yourself, see `sonics_hook.py`.

## Licence and patents

The tool is [MIT-licensed](LICENSE) and contains no trained weights and no code from the detectors it was tested against.
**The licence does not cover other people's patents.** Deezer has applied for two patents on detecting synthetic music. The applications were published in June 2026, and I have not read the claims.
This tool only describes a file and does not classify it as AI. If you plan to sell something built on the comb test, get advice first.

## For developers

`diagnostics.py` and `web/forensics.js` are the same algorithm twice, and `findings.py` and `web/findings.js` pick the same sentences. `pytest tests` checks that they agree, and that the shared files in `assets/` match `web/`.
