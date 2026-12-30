# WhyFlagged

Your song was called AI and it isn't? This tool looks for things in the file that make AI-music detectors go wrong, and explains each one.
**It gives no AI score of its own.** It comes out of [a study of open detectors](https://github.com/niallgiblin/ai-music-detector-study/blob/main/README.md).

- **In the browser:** open [WhyFlagged](https://niallgiblin.github.io/ai-music-detector-study/), or [`web/index.html`](https://github.com/niallgiblin/ai-music-detector-study/blob/main/web/index.html) from a copy of this repository, and drop files in to scan them, compare before & after, or write an [appeal](#write-an-appeal). Nothing is uploaded, it works offline (WAV, MP3, FLAC, OGG, M4A, AIFF), and measurements run off the UI thread when served over HTTP(S).
- **On the command line:** `pip install whyflagged` (needs only numpy, scipy and soundfile; ffmpeg for formats like M4A).

```bash
whyflagged scan song.wav                                   # findings in the terminal
whyflagged scan my_album/ --html report.html --json report.json
whyflagged compare dry.wav processed.wav --html diff.html  # what did this plugin add?
whyflagged explain song.wav --stems my_stems/              # which frequencies or stem set an open detector off?
whyflagged appeal song.wav                                 # a letter that asks a person to review the song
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

## Explain a flag

`scan` looks at the file. `explain` asks the detectors: it runs the four open SpecTTTra models and the Fourier detector [`lofcz`](https://huggingface.co/lofcz/ai-music-detector), and for each one that flags the song it swaps parts of the song for ordinary human music and scores it again.
The parts whose removal lowers the score most are what the detector reacted to.

```bash
pip install "sonics @ git+https://github.com/awsaf49/sonics@9156ffa"   # the SpecTTTra models (MIT), not included; lofcz (MIT) downloads its small weights by itself
whyflagged explain song.wav                                            # by frequency
whyflagged explain song.wav --stems my_stems/ --html why.html          # and by stem: a folder with 2 to 8 files that add up to the song
whyflagged explain song.wav --music my_other_songs/                    # swap in 6 or more of your own songs instead
```

- It listens to 120 s of the song. It needs ffmpeg.
- It checks itself: four songs that had no part in the answer are swapped in, and it tells you how often that removed the flag, for the blamed parts and for others. If the blamed parts do no better, it says that nothing stands out.
- `--ast` also asks a 60 s transformer. It is a 700 MB download, takes about 3 minutes per song, and its authors state no licence.
- The twelve songs it swaps in are free to share, under CC BY: [credits](https://github.com/niallgiblin/ai-music-detector-study/blob/main/whyflagged/assets/music/CREDITS.md).

**How far to trust it.** Tested on 22 false flags of human songs, one of which did not come back, with music that had no part in the answer:

| Swapped for other music | Flags | Score fell further than with other parts | Flag gone: blamed / other parts |
| --- | ---: | ---: | ---: |
| The two blamed frequency ranges | 21 | 20 of 21 | 99% / 83% |
| The blamed stem | 16 | 16 of 16 | 100% / 77% |

These 22 flags are from the SpecTTTra models and the 60 s transformer. `lofcz` flagged none of the study's 195 human songs, so it was tested on human songs with bands from Suno songs planted in them: it found the planted bands in 10 of 10.

- **Swapping almost anything removes most flags.** The answer ranks the parts. It does not prove that one part alone is to blame.
- **Other replacement music can give another answer.** Against an earlier test with different songs, the strongest range was the same in 13 of 21 flags and the strongest stem in 11 of 16.
- **It explains open detectors only.** Details: [Stage E](https://github.com/niallgiblin/ai-music-detector-study/blob/main/STAGE_E_EXPLAIN.md).
- **Its detectors are steady.** Rounding, dither, a 0.1 dB volume change or a trip through 48 kHz cleared none of their 21 flags on human songs ([Stage F](https://github.com/niallgiblin/ai-music-detector-study/blob/main/STAGE_F_INAUDIBLE.md)).

## Write an appeal

A distributor turned your song down as AI, and it isn't? `appeal` makes a letter to fill in, print and send. In the browser, click **Write an appeal** on a scanned file.

```bash
whyflagged appeal song.wav                                 # writes song.appeal.html
whyflagged appeal song.wav --explain --stems my_stems/     # adds what the open detectors said
```

- **You fill in** who made the song and how, and tick the evidence you can send. Empty fields and unticked evidence are not printed. What you type stays on the page and is gone when you close it.
- **The tool fills in** every finding, in words for a reviewer, and the file's SHA-256 fingerprint. Findings that count against the song are printed too. In a test, the letter for a Suno song said that it carries marks like Suno's.
- **The letter is not enough by itself.** MusicHub says that written statements and screenshots can't replace recordings or project files, and it allows 7 days to appeal.
- **Where the checklist comes from:** the help pages of [Ditto](https://support.dittomusic.com/en/articles/16038555-my-release-was-flagged-as-ai-generated-how-do-i-prove-it-isn-t) (30 November 2026) and [MusicHub](https://intercom.help/music-hub/en/articles/13602355-musichub-s-ai-policies-and-procedures) (10 February 2026), read on 30 December 2026. Other services can ask for other things.
- **Not tested:** whether a letter like this gets a song accepted. No distributor has seen one.

## How far to trust the comb test

**It rarely accuses human audio, and it misses a lot.** Share of files where it reported a neural decoder:

| Human audio | Files | Reported |
| --- | --- | --- |
| FMA songs | 120 | 0% |
| Other FMA songs with a random held synth chord added | 120 | 0% |
| MUSDB mixes (mono) | 49 | 0% |
| MUSDB mixes (stereo WAV) | 49 | 0% |
| MUSDB mixes saved as 48 kHz MP3 | 135 | 0% |
| MUSDB vocals (one was too quiet in the highs to test) | 49 | 0% |
| Guitar: dry, amp plugin, NAM captures (60 each) | 240 | 0% |
| **Electronic FMA songs** ([Stage H](https://github.com/niallgiblin/ai-music-detector-study/blob/main/STAGE_H_ELECTRONIC.md)) | 200 | **1.5%** |
| Other FMA songs, one per artist (Stage H) | 200 | 0% |
| New FMA songs, about half electronic ([Stage I](https://github.com/niallgiblin/ai-music-detector-study/blob/main/STAGE_I_COMBS.md)) | 393 | 0.3% |

| Audio that went through a decoder | Files | Named correctly |
| --- | --- | --- |
| Songs through EnCodec 48 kHz | 30 | 77% |
| Songs through EnCodec 24 kHz | 60 | 33% |
| Guitar through EnCodec 48 kHz | 60 | 80% |
| Vocals separated by HTDemucs | 49 | 90% |
| Backing tracks separated by HTDemucs | 49 | 43% |
| Vocals through the BigVGAN vocoder | 49 | 49% |
| Vocals converted to another singer by Seed-VC | 49 | 98% |
| Full mix with a Seed-VC vocal | 49 | 51% |
| Full mix with a BigVGAN vocal | 49 | 0% |
| ACE-Step songs (first version, 3.5B) | 30 | 100% |
| Udio songs (v1, stereo side channel) | 40 | 100% |
| Udio songs (v1.5 / from 2025, [Stage G](https://github.com/niallgiblin/ai-music-detector-study/blob/main/STAGE_G_GENERATORS.md)) | 40 / 40 | 92% / 78% |
| YuE songs, named as Suno's comb | 40 | 90% |
| DiffRhythm songs | 40 | 8% |
| ACE-Step 1.5 songs, 78% of them mistaken for mains hum | 280 | 0% |
| Suno v4.5 to v5.5 songs | 90 | 100% |
| Suno v4 songs | 33 | 97% |
| Suno v3 and v3.5 songs | 47 | 98% |

**Suno (since 0.2.0; fixed 200 Hz hum-overlap suppression in 0.3.1):** its songs leave a 200 Hz comb, and so do songs by YuE. The rule was chosen on 120 other Suno songs; none of the 931 human files in the validation got this label.
The 200 Hz spacing is measured, since Suno does not publish its model. One guitar loop from a commercial sample library also carries a 200 Hz comb, and I could not find out why. So the tool names the likeness, not the source.
**Udio (since 0.3.1):** Udio songs leave a 46.875 Hz (48 kHz / 1024) comb concentrated in the stereo side channel (`L - R`), which mono downmixing hides. When stereo mid (`L + R`) finds no decoder comb, `scan` checks the side channel too (`40/40` Udio v1 songs in this dataset, replicated on `10/10` Udio v1 and `19/20` Udio v1.5 from an independent corpus, with `0/49` stereo human mixes flagged). If a track has already been summed to mono, this comb is gone.
**Time-stretching (since 0.4.0):** stretching audio with a phase vocoder leaves a comb without any AI. Before, 57 of 80 human files stretched with `librosa` were said to carry a decoder's comb. Now it is 1, and they get a note that names time-stretching ([Stage I](https://github.com/niallgiblin/ai-music-detector-study/blob/main/STAGE_I_COMBS.md)). This works for the usual window of 2048 samples. A window of 1024 leaves the same comb as HTDemucs, and 37 of 40 such files still get the decoder label. In return, one of the 49 BigVGAN vocals and one of the 40 Udio songs from 2025 are now called time-stretching.

For BigVGAN I added its 86.13 Hz spacing after looking at these same vocals, so expect a little less on others. The Seed-VC files played no part in the tuning, but were made with a fast setting that makes the comb stronger; expect fewer hits in mixes.
Stems from Mel-Band RoFormer, a separator without upsampling layers, have no known comb: it reported none in 98 files.

**Coded sections:** it found 12 of 16 songs' 30 s EnCodec section, usually within 4 s at each end, and reported a section in none of 70 human songs.
Tables: [rates](https://github.com/niallgiblin/ai-music-detector-study/blob/main/results/whyflagged_validation.csv), [files](https://github.com/niallgiblin/ai-music-detector-study/blob/main/results/whyflagged_validation_items.csv), [sections](https://github.com/niallgiblin/ai-music-detector-study/blob/main/results/whyflagged_sections.csv). Script: [src/check_whyflagged.py](https://github.com/niallgiblin/ai-music-detector-study/blob/main/src/check_whyflagged.py).

- **A decoder comb is not proof of AI.** Human guitar through a neural codec, or a human vocal pulled from a mix by a stem separator, carries the same marks.
- **No comb is not proof of a human.** See the misses above. It also named nothing in 86 Splice Variations, which are made by AI. A 1% speed change is enough to hide a decoder.
- **One processed stem in a full mix is hit and miss.** It found half of the Seed-VC vocals and none of the BigVGAN ones. In an earlier test, a guitar that had been through EnCodec stayed hidden.
- **It knows a few decoder families only,** and it says "unidentified" for the rest. A decoder that works in 50 Hz steps, such as ACE-Step 1.5's, looks like mains hum to it. A rule for that comb was tested and left out: it also named 10 of 240 human songs with a held synth chord.
- **Human music can carry a decoder's comb without any AI tool:** 3 of 200 electronic songs in one test and 1 of 393 songs in the next. Time-stretching is one known cause.
- **It does not explain most ordinary false flags.** Open detectors flagged 26 of 195 human songs in the study. `scan` had a warning for none of them. `explain` is made for those ([above](#explain-a-flag)).
- **It says nothing about any company's detector.** Only open ones were tested.

## Optional second opinion

`whyflagged scan song.wav --sonics` also runs the 5 s SpecTTTra models from [SONICS](https://github.com/awsaf49/sonics) (MIT), using the same loudness normalisation, MP3 format (when ffmpeg is installed) and mean-probability score as `whyflagged explain`. Nothing is bundled; install the package yourself, see `sonics_hook.py`.

## Licence and patents

The code is [MIT-licensed](https://github.com/niallgiblin/ai-music-detector-study/blob/main/whyflagged/LICENSE) and contains no trained weights and no code from the detectors it was tested against. The songs in `assets/music` keep [their own licences](https://github.com/niallgiblin/ai-music-detector-study/blob/main/whyflagged/assets/music/CREDITS.md).
**The licence does not cover other people's patents.** Deezer has two pending European applications on detecting synthetic music, with counterparts in the US. They were filed in December 2024 and published in June 2026. I read their claims on 30 December 2026. This is a description, not legal advice:

- [EP4765117A1](https://patents.google.com/patent/EP4765117A1/en) claims a method that averages a spectrogram over time, frequency by frequency, and uses the result to classify a song as synthetic.
- [EP4765118A1](https://patents.google.com/patent/EP4765118A1/en) claims the same idea for blocks of raw audio samples.
- **`explain` comes closest:** the `lofcz` detector it runs takes the steps of the first one. So do the study's own Fourier detectors.
- **`scan` and `compare` also average the spectrum over time,** but they only name what may have left a comb. They never classify a song as AI.

An application is not a granted patent, and its claims can still change. If you plan to sell something built on this, get advice first.

## For developers

`diagnostics.py` and `web/forensics.js` are the same algorithm twice, and `findings.py` and `web/findings.js` pick the same sentences. `pytest tests` checks that they agree, and that the shared files in `assets/` match `web/`.
