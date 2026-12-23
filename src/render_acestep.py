"""Generate 30 uncompressed 44.1 kHz WAV tracks locally with ACE-Step-v1-3.5B across 10 genres (STAGE_D_PROTOCOL.md).

Run with the dedicated arm64 Python 3.11 environment:
    PYTHONPATH=data/stage_d/third_party/ACE-Step .venv-acestep/bin/python src/render_acestep.py --limit 1
    PYTHONPATH=data/stage_d/third_party/ACE-Step .venv-acestep/bin/python src/render_acestep.py
"""
import argparse, csv, gc, os, pathlib, sys, time

os.environ.setdefault("ACE_PIPELINE_DTYPE", "bfloat16")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import soundfile as sf
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
ACESTEP_REPO = ROOT / "data" / "stage_d" / "third_party" / "ACE-Step"
if str(ACESTEP_REPO) not in sys.path:
    sys.path.insert(0, str(ACESTEP_REPO))

CKPT_DIR = ROOT / "data" / "stage_d" / "checkpoints"
OUT_DIR = ROOT / "data" / "stage_d" / "modern_gen" / "acestep_wav"
META_CSV = ROOT / "data" / "meta" / "stage_d_acestep.csv"
SEED0 = 20261223

# 30 deterministic tracks across 10 genres (15 vocal, 15 instrumental)
TRACKS = [
    # 1. Indie Rock (2 vocal, 1 inst)
    ("indie_rock", "indie rock, jangly electric guitar, live drums, melodic bass, warm male vocals, 118 bpm",
     "[verse]\nStreetlights flicker on the wet pavement\nChasing echoes where the summer went\nEvery chord rings out across the night\nHolding on until the morning light"),
    ("indie_rock", "post-punk revival, driving bassline, crisp snare, overdriven rhythm guitar, female vocals",
     "[chorus]\nWe run faster than the city trains\nDancing reckless in the April rains\nTurn the amplifier up to ten\nNever looking back at yesterday again"),
    ("indie_rock", "math rock, indie instrumental, clean tapping electric guitars, tight acoustic drum groove", "[inst]"),
    # 2. Jazz (1 vocal, 2 inst)
    ("jazz", "classic jazz quartet, upright bass walking, brushed snare, smoky tenor saxophone, grand piano", "[inst]"),
    ("jazz", "vocal jazz, warm contralto female singer, Rhodes electric piano, upright bass, swing brushes",
     "[verse]\nMidnight settles on the avenue\nSilver moonbeams in a glass of blue\nSoft piano plays a gentle sigh\nWhile the quiet hours drift on by"),
    ("jazz", "modern jazz fusion, fretless bass solo, syncopated ride cymbal, warm brass chords, 108 bpm", "[inst]"),
    # 3. Synthwave (1 vocal, 2 inst)
    ("synthwave", "80s synthwave, analog arpeggiated bass, gated reverb snare, lush polysynth leads, 110 bpm", "[inst]"),
    ("synthwave", "dreamwave, synthpop, shimmering chorus synths, punchy drum machine, airy female vocals",
     "[chorus]\nNeon skyline burning in the haze\nLost inside electric midnight maze\nChrome reflections on the coastal drive\nIn the glow we finally feel alive"),
    ("synthwave", "darksynth, cyberpunk electro, pulsing sawtooth bass, retro analog brass stabs, instrumental", "[inst]"),
    # 4. Acoustic Folk (2 vocal, 1 inst)
    ("folk", "indie folk, fingerpicked acoustic guitar, warm cello, intimate male vocals, organic room sound",
     "[verse]\nPine trees whisper by the river bend\nOld wooden bridge where the footpaths end\nCarry stories in an open hand\nWalking slowly through the quiet land"),
    ("folk", "americana bluegrass, mandolin, acoustic guitar flatpicking, upright bass, bright fiddle", "[inst]"),
    ("folk", "contemporary folk ballad, acoustic strumming, soft vocal harmonies, harmonica, gentle percussion",
     "[verse]\nLantern glowing on the porch outside\nAutumn leaves upon the hillside wide\nSing a chorus for the ones we knew\nUnderneath a sky of faded blue"),
    # 5. Hip-Hop (2 vocal, 1 inst)
    ("hip_hop", "boom bap hip hop, dusty vinyl piano sample, punchy kick and crisp snare, male rap vocals, 92 bpm",
     "[verse]\nStep on the concrete, notebook full of lines\nCounting up the rhythm in between the signs\nBassline heavy like a subway track\nOnce the beat drops there is no turning back"),
    ("hip_hop", "lo-fi chillhop instrumental, Rhodes chords, swung drum break, warm sub bass, mellow trumpet", "[inst]"),
    ("hip_hop", "melodic trap, 808 bass glides, crisp hi-hat rolls, atmospheric synth bells, rhythmic vocals",
     "[chorus]\nLate night studio, speakers on the wall\nBuilding from nothing till we stand up tall\nEvery single measure locked inside the groove\nWatch the whole horizon shift with every move"),
    # 6. Cinematic Orchestral (3 inst)
    ("orchestral", "cinematic orchestral score, sweeping legato strings, French horns, timpani crescendo, epic", "[inst]"),
    ("orchestral", "intimate chamber strings, solo violin melody, harp arpeggios, soft woodwinds, emotional", "[inst]"),
    ("orchestral", "dramatic symphonic adventure, staccato cellos, brass fanfare, orchestral percussion, 124 bpm", "[inst]"),
    # 7. Deep House / Electronic (1 vocal, 2 inst)
    ("deep_house", "deep house, four-on-the-floor kick, warm analog chords, rolling sub bass, shuffling hi-hats, 122 bpm", "[inst]"),
    ("deep_house", "vocal house, soulful female diva vocals, piano stabs, groovy bassline, crisp club percussion, 124 bpm",
     "[chorus]\nFeel the rhythm rising from the floor\nOpen up and let the music pour\nHands together underneath the lights\nMoving closer through the summer nights"),
    ("deep_house", "melodic techno, hypnotic synth arpeggio, deep reverberant kick, crisp open hats, atmospheric pads", "[inst]"),
    # 8. Neo-Soul / R&B (2 vocal, 1 inst)
    ("neo_soul", "neo-soul, laid-back pocket drums, warm Wurlitzer piano, round electric bass, smooth female vocals",
     "[verse]\nGolden sunlight through the window blinds\nSlowing down the pace inside our minds\nSweet harmony floating in the air\nNothing else tonight can even compare"),
    ("neo_soul", "contemporary R&B, silky male falsetto, lush seventh chords, clean guitar licks, tight rimshot groove",
     "[chorus]\nStay right here until the stars fade out\nYou are everything I dream about\nEvery heartbeat falling into time\nLike a melody that finds its rhyme"),
    ("neo_soul", "funk soul instrumental, clavinet groove, horn section stabs, slap bass, tight live breakbeat", "[inst]"),
    # 9. Heavy Metal (2 vocal, 1 inst)
    ("metal", "melodic heavy metal, high-gain dual guitars, double kick drums, thunderous bass, powerful clean vocals",
     "[chorus]\nThrough the storm of iron and flame\nCarve the thunder into our name\nSteel guitars across the darkened sky\nRaise the banner where the eagles fly"),
    ("metal", "progressive metal instrumental, tight palm-muted riffs, odd time signature drums, soaring guitar solo", "[inst]"),
    ("metal", "hard rock, crunchy Marshall guitar riff, punchy stadium drums, gritty rock vocals, 130 bpm",
     "[verse]\nEngines roaring on the open strip\nLightning cracking from a fingertips\nLoud and heavy through the wall of sound\nShaking every stone beneath the ground"),
    # 10. Ambient / Downtempo (1 vocal, 2 inst)
    ("ambient", "ambient electronic, evolving granular synth pads, gentle piano echoes, spacious shimmer reverb", "[inst]"),
    ("ambient", "downtempo electronica, trip-hop beat, upright bass, ethereal female vocals, Rhodes piano, 84 bpm",
     "[verse]\nDrifting softly over silver seas\nQuiet voices carried on the breeze\nTime dissolves into a gentle stream\nWaking slowly inside a lucid dream"),
    ("ambient", "post-rock ambient build, tremolo reverb electric guitars, warm synth drone, slow cinematic drums", "[inst]"),
]


def build_pipeline():
    from acestep.pipeline_ace_step import ACEStepPipeline

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    snaps = sorted((CKPT_DIR / "models--ACE-Step--ACE-Step-v1-3.5B" / "snapshots").glob("*"))
    ckpt_target = str(snaps[-1]) if snaps else str(CKPT_DIR)
    pipe = ACEStepPipeline(
        checkpoint_dir=ckpt_target,
        dtype="bfloat16",
        torch_compile=False,
        cpu_offload=False,
        overlapped_decode=False,
    )
    pipe.load_checkpoint(pipe.checkpoint_dir)
    # Keep the small MusicDCAE + ADaMoSHiFiGANV1 vocoder (~400 MB) in full float32 so waveform synthesis has zero bfloat16 rounding artifacts.
    pipe.music_dcae = pipe.music_dcae.to(pipe.device, dtype=torch.float32).eval()
    return pipe


def decode_and_save(pipe, latents, out_wav: pathlib.Path, sr: int | None = None):
    """Decode latents through MusicDCAE + ADaMoSHiFiGANV1. sr=None keeps the vocoder's native 44,100 Hz output."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    with torch.no_grad():
        actual_sr, pred_wavs = pipe.music_dcae.decode_overlap(latents.to(pipe.device, dtype=torch.float32), sr=sr)
    wav = pred_wavs[0].cpu().float().numpy().T  # (samples, channels)
    sf.write(out_wav, wav, actual_sr, subtype="PCM_16")
    return wav, actual_sr


def generate_one(pipe, prompt: str, lyrics: str, seed: int, duration: float, steps: int):
    """Run text2music diffusion and return raw latents before vocoder decoding."""
    batch_size = 1
    random_generators, _ = pipe.set_seeds(batch_size, [seed])
    retake_generators, _ = pipe.set_seeds(batch_size, [seed])

    texts = [prompt]
    encoder_text_hidden_states, text_attention_mask = pipe.get_text_embeddings(texts)
    encoder_text_hidden_states = encoder_text_hidden_states.repeat(batch_size, 1, 1)
    text_attention_mask = text_attention_mask.repeat(batch_size, 1)

    lyric_token_idx = torch.tensor([0]).repeat(batch_size, 1).to(pipe.device).long()
    lyric_mask = torch.tensor([0]).repeat(batch_size, 1).to(pipe.device).long()
    if len(lyrics) > 0:
        lyric_token_idx = pipe.tokenize_lyrics(lyrics, debug=False)
        lyric_mask = [1] * len(lyric_token_idx)
        lyric_token_idx = torch.tensor(lyric_token_idx).unsqueeze(0).to(pipe.device).repeat(batch_size, 1)
        lyric_mask = torch.tensor(lyric_mask).unsqueeze(0).to(pipe.device).repeat(batch_size, 1)

    speaker_embeds = torch.zeros(batch_size, 512).to(pipe.device).to(pipe.dtype)
    encoder_text_hidden_states_null = pipe.get_text_embeddings_null(texts)
    encoder_text_hidden_states_null = encoder_text_hidden_states_null.repeat(batch_size, 1, 1)

    with torch.no_grad():
        latents = pipe.text2music_diffusion_process(
            duration=duration,
            encoder_text_hidden_states=encoder_text_hidden_states,
            text_attention_mask=text_attention_mask,
            speaker_embds=speaker_embeds,
            lyric_token_ids=lyric_token_idx,
            lyric_mask=lyric_mask,
            guidance_scale=15.0,
            omega_scale=10.0,
            infer_steps=steps,
            random_generators=random_generators,
            scheduler_type="euler",
            cfg_type="apg",
            guidance_interval=0.5,
            guidance_interval_decay=0.0,
            min_guidance_scale=3.0,
            oss_steps=[],
            encoder_text_hidden_states_null=encoder_text_hidden_states_null,
            use_erg_lyric=True,
            use_erg_diffusion=True,
            retake_random_generators=retake_generators,
            retake_variance=0.5,
            add_retake_noise=False,
            guidance_scale_text=0.0,
            guidance_scale_lyric=0.0,
            repaint_start=0,
            repaint_end=0,
            src_latents=None,
            audio2audio_enable=False,
            ref_audio_strength=0.5,
            ref_latents=None,
        )
    return latents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=len(TRACKS), help="Number of tracks to render (default: 30)")
    ap.add_argument("--duration", type=float, default=31.0, help="Seconds per track (default: 31.0 so >=30s unpadded)")
    ap.add_argument("--steps", type=int, default=27, help="Euler diffusion steps (default: 27, ACE-Step fast preset)")
    ap.add_argument("--overwrite", action="store_true", help="Re-render tracks that already exist")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    META_CSV.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pipe = None
    meta_rows = []

    for idx, (genre, prompt, lyrics) in enumerate(TRACKS[: args.limit], start=1):
        item = f"acestep_{idx:02d}"
        seed = SEED0 + idx
        out_wav = OUT_DIR / f"{item}.wav"
        is_inst = lyrics.strip() == "[inst]"

        if out_wav.exists() and not args.overwrite:
            info = sf.info(out_wav)
            meta_rows.append(dict(item=item, genre=genre, vocal=int(not is_inst), seed=seed,
                                  sr=info.samplerate, seconds=round(info.duration, 3), steps=args.steps, prompt=prompt))
            print(f"[{idx:02d}/{args.limit}] Cached {out_wav.name} ({info.samplerate} Hz, {info.duration:.1f}s)", flush=True)
            continue

        if pipe is None:
            print(f"Loading ACE-Step-v1-3.5B (dtype={os.environ['ACE_PIPELINE_DTYPE']}, vocoder=float32)...", flush=True)
            pipe = build_pipeline()
            print(f"Pipeline ready on {pipe.device} in {time.time() - t0:.1f}s", flush=True)

        ts = time.time()
        latents = generate_one(pipe, prompt=prompt, lyrics=lyrics, seed=seed, duration=args.duration, steps=args.steps)
        wav, sr = decode_and_save(pipe, latents, out_wav, sr=None)  # native 44,100 Hz vocoder output

        # On track 01, also save ACE-Step's default 48 kHz resampled WAV to verify resampling invariance.
        if idx == 1:
            check_48k = OUT_DIR.parent / "acestep_48k_check" / f"{item}_48k.wav"
            decode_and_save(pipe, latents, check_48k, sr=48000)

        peak = float(np.abs(wav).max())
        rms = float(np.sqrt((wav.astype(np.float64) ** 2).mean()))
        if not np.isfinite(peak) or rms < 1e-4:
            raise RuntimeError(f"Invalid audio generated for {item}: peak={peak}, rms={rms}")

        del latents
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        dt = time.time() - ts
        meta_rows.append(dict(item=item, genre=genre, vocal=int(not is_inst), seed=seed,
                              sr=sr, seconds=round(len(wav) / sr, 3), steps=args.steps, prompt=prompt))
        print(f"[{idx:02d}/{args.limit}] Rendered {out_wav.name} ({genre}, {'inst' if is_inst else 'vocal'}) | {sr} Hz, {len(wav)/sr:.1f}s, peak={peak:.3f}, rms={rms:.3f} in {dt:.1f}s", flush=True)

    if args.limit == len(TRACKS) or not META_CSV.exists():
        with open(META_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["item", "genre", "vocal", "seed", "sr", "seconds", "steps", "prompt"])
            w.writeheader()
            w.writerows(meta_rows)
        print(f"Wrote metadata to {META_CSV} ({len(meta_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
