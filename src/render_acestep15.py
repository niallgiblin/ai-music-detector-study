"""30 songs with ACE-Step 1.5 (turbo, 2B), the prompts and seeds of Stage D: 31 s, 48 kHz WAV -> data/stage_g/acestep_1_5 (STAGE_G_PROTOCOL.md).

    data/stage_g/third_party/ACE-Step-1.5/.venv/bin/python src/render_acestep15.py [n]
    data/stage_g/third_party/ACE-Step-1.5/.venv/bin/python src/render_acestep15.py new      the 14 prompts with vocals, with other seeds -> data/stage_i/acestep_new (STAGE_I_PROTOCOL.md)
The repository is cloned there at 2e59c9d0 and installed with an arm64 Python (UV_PYTHON=/opt/homebrew/bin/python3.11 uv sync); the weights are ACE-Music/Ace-Step1.5 at 19671f40 in its folder `checkpoints`.
Its defaults: 8 steps, Euler, DCW on, peak at -1 dBFS. Without the language model that can rewrite prompts, so the prompts are used as written.
"""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
import csv, pathlib, shutil, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parents[1]; REPO = ROOT / "data/stage_g/third_party/ACE-Step-1.5"; OUT = ROOT / "data/stage_g/acestep_1_5"
from render_acestep import TRACKS, SEED0
sys.path[:] = [str(REPO)] + [p for p in sys.path if "stage_d" not in p]                # render_acestep puts the older ACE-Step first, and both packages are called acestep


def main(n, new=False):
    import numpy as np, soundfile as sf, torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    class Handler(AceStepHandler):
        """In bfloat16, as the weights are published and as the project runs them on Nvidia cards. On a Mac it takes 32 bits and a second copy for MLX: 19 GB, too much for 16 GB of memory."""
        dtype = property(lambda s: torch.bfloat16, lambda s, v: None)

    out = ROOT / "data/stage_i/acestep_new" if new else OUT; out.mkdir(parents=True, exist_ok=True); model = None; rows = []; SEED = SEED0 + 1000 * new
    for i, (genre, prompt, lyrics) in enumerate(TRACKS[:n], 1):
        if new and lyrics.strip() == "[inst]": continue
        f = out / f"acestep15_{i:02d}.wav"; inst = lyrics.strip() == "[inst]"; t = time.time()
        if not f.exists():
            if model is None:
                model = Handler(); said, ok = model.initialize_service(project_root=str(REPO), config_path="acestep-v15-turbo", device="auto", use_mlx_dit=False); print(said, f"{time.time() - t:.0f}s", flush=True)
                if not ok: sys.exit("could not load the model")
            with tempfile.TemporaryDirectory() as tmp:
                r = generate_music(model, None, GenerationParams(caption=prompt, lyrics="[Instrumental]" if inst else lyrics, instrumental=inst, vocal_language="unknown" if inst else "en", duration=31.0, inference_steps=8, seed=SEED + i, thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False), GenerationConfig(batch_size=1, use_random_seed=False, seeds=[SEED + i], audio_format="wav"), save_dir=tmp)
                if not r.success: sys.exit(f"{f.name}: {r.error}")
                shutil.move(r.audios[0]["path"], f)
        x, sr = sf.read(f, always_2d=True); rms = float(np.sqrt((x ** 2).mean()))
        if not np.isfinite(rms) or rms < 1e-3: sys.exit(f"{f.name} is silent or broken")
        rows.append(dict(item=f.stem, genre=genre, vocal=int(not inst), seed=SEED + i, sr=sr, seconds=round(len(x) / sr, 2), channels=x.shape[1], prompt=prompt)); print(f"{i}/{n} {f.name} {genre} {sr} Hz {len(x) / sr:.1f}s rms {rms:.3f} in {time.time() - t:.0f}s", flush=True)
    with open(ROOT / f"data/meta/stage_{'i' if new else 'g'}_acestep15.csv", "w", newline="") as o: w = csv.DictWriter(o, rows[0]); w.writeheader(); w.writerows(rows)


if __name__ == "__main__": main(len(TRACKS), True) if sys.argv[1:] == ["new"] else main(int(sys.argv[1]) if len(sys.argv) > 1 else len(TRACKS))
