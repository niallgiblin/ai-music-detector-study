# Stage H protocol: is electronic music flagged more often?

Written 28 Dec 2026, before any song below was downloaded or scored. Later changes are dated at the bottom.

## Why

The study's human songs are mostly live rock and pop. Artists who report false flags often make electronic music: quantised, synthetic, and without a microphone. Stage B showed that one held synth chord can already fool one kind of detector.

## Material

From the Free Music Archive catalogue (2008-2017, before AI song generators existed), so every song is human by date.

| Set | Songs | Genre tags |
| --- | ---: | --- |
| `techno_house` | 40 | Techno, House, Minimal Electronic, Dance |
| `synth_pop` | 40 | Synth Pop, New Wave |
| `industrial_goth` | 40 | Industrial, Goth (nearest to darkwave and EBM) |
| `chip` | 40 | Chip Music, Chiptune |
| `breaks` | 40 | Drum & Bass, Dubstep, Breakbeat, Jungle, Breakcore |
| `other` (control) | 200 | none of the above, nor any other electronic, ambient, experimental, hip-hop or spoken tag |

- 125 to 480 s long, 192 kbps or more, not used in the study before, **one song per artist** over all sets, in a seeded random order. A song that cannot be downloaded or is shorter than 120 s is replaced by the next.
- The first 6 MB of each file, and 120 s of that, as for the study's other FMA songs.
- The archive has no tag for synthwave, and the catalogue cannot say which songs were quantised or made without a microphone.

## Measures

The nine detectors at 120 s, threshold 0.5, audio in full precision, and WhyFlagged 0.3.1.

- **Main result:** the share of songs flagged by at least one of nine detectors, the 200 electronic songs against the 200 others. Fisher's exact test, two-sided, with a Newcombe 95% interval for the difference.
- Per detector: the same test, Holm over nine.
- The five genres are described, not tested. 40 songs give an interval of about 10 points either way.
- WhyFlagged: how often it names a decoder, which would be a false accusation, and whether `scan` warns about the flagged songs.

With 200 against 200 songs, a rise from 13% (the rate in the study's 195 songs) to 26% would be found 9 times in 10, a rise to 20% less than half the time.

## Predictions

1. More electronic songs than others are flagged by at least one detector.
2. `cepstral_codec` flags more electronic songs than others, most of all in `chip`.
3. `lofcz` and `fourier_codec` flag at most 2% of electronic songs.
4. WhyFlagged names a decoder in at most 2% of electronic songs.

## Not covered

No commercial plugins (Ozone, Melodyne, Auto-Tune, ToneX) are installed here, and there are no songs that a distributor really rejected. Both need material from the author.

## Changes to this protocol

None yet.
