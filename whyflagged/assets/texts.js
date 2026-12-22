/* Every sentence the tool can say, shared by the command line (whyflagged/findings.py reads this file) and the web page. Must stay valid JSON between the braces. */
const WHYFLAGGED_TEXTS = {
  "headline": "WhyFlagged measures things that make AI-music detectors go wrong. It does not say whether a file is AI.",
  "ok": "Nothing found",
  "info": "Good to know",
  "caution": "Could cause a flag",
  "comb_encodec_family": ["caution", "A comb typical of an EnCodec-type decoder", "The highs carry peaks at a fixed {hz} Hz spacing, which EnCodec-type audio codecs leave behind. Detectors that look for upsampling traces react to this. It means the sound passed through such a decoder. It does not say who wrote or played the music: human guitar run through EnCodec looks the same."],
  "comb_upsampler_44k1": ["caution", "A comb typical of a stem separator or an AI voice changer", "The highs carry peaks at a fixed {hz} Hz spacing. HTDemucs-type stem separators leave them 43.07 Hz apart, or multiples of that. Voice changers built on the BigVGAN vocoder, such as Seed-VC, leave 86.13 Hz. Other neural decoders that work at 44.1 kHz can do the same. If you used such a tool, that is the likely source, even when every note was sung or played by a person."],
  "comb_hardware": ["info", "Mains hum or converter noise", "The highs carry peaks at a fixed {hz} Hz spacing, which fits {detail}. The usual source is pickups, cables, power supplies or audio interfaces, and hum is no sign of AI. But it can cover up a decoder comb, and a decoder that works in 50 Hz steps, such as MusicGen's, looks the same."],
  "comb_unidentified": ["info", "A regular comb, possibly a held note", "The highs carry peaks at a fixed {hz} Hz spacing, {detail}. Held synth notes and chords do this in human music all the time. It fits no decoder this tool knows, so it is not evidence of AI, but a careless detector could stumble over it."],
  "comb_none": ["ok", "No regular comb in the highs", "None of the decoder patterns this tool knows showed up. That does not prove a file is human: many AI songs and separated stems leave nothing this test can see."],
  "comb_untestable": ["info", "The comb test could not run", "The test needs clean highs from 5 kHz up to at least 9 kHz, and this file has none. Try the original, full-quality file."],
  "section": ["caution", "A decoder comb in part of the song", "It shows up around {spans} and not elsewhere. A loop, sample or pasted section that went through a neural decoder would look like this. The times are good to about 8 seconds."],
  "cutoff_low": ["caution", "The highs stop at {khz} kHz", "That fits {cause}. File format alone can mislead detectors: in the study, one trained without matched formats flagged 97-100% of human songs after a 16 kHz, 35 kbps MP3 step. Upload the original instead of a rip."],
  "cutoff_high": ["info", "The highs stop at {khz} kHz", "That fits {cause}. It is common and rarely a problem on its own, but the original file is always the safer upload."],
  "rate_low": ["caution", "Low sample rate: {khz} kHz", "Everything above {half} kHz is missing. Detectors trained on full-quality music can mistake the format for the content."],
  "silence": ["caution", "A lot of silence: {percent}% of the file", "Some detectors were never trained on silence. In the study, two published models went from flagging 2-5% of human songs to 68-98% when the songs were padded with silence. Trim the start and the end."],
  "short": ["info", "Shorter than two minutes", "Some detectors need 120 s and fill the rest with silence, which got most human songs flagged in the study. If you can, test the full song rather than a clip."],
  "clipping": ["info", "Clipped peaks: {count} flat tops", "The loudest peaks are cut off flat. In the study, 6 dB of hard clipping did not get more human songs flagged, so this is a sound-quality note rather than a likely cause."],
  "overs": ["info", "Peaks above full scale: {peak} dBTP", "Players and encoders can clip these peaks. A ceiling of -1 dBTP avoids that. Detectors are unlikely to care."]
};
if (typeof module !== "undefined" && module.exports) module.exports = WHYFLAGGED_TEXTS;
