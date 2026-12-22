"""Follow-up C: an open stand-in for Splice Variations.

MusicGen-small hears 8 s of a human guitar clip and generates the next 20 s, so the result keeps the original's character but is
AI-made. This is NOT Splice's model (which is not public); it only shows how these detectors treat AI audio derived from human guitar.
Writes data/final_gen/{human,codec32,generated}/<id>.wav: the true next 20 s, the same 20 s through MusicGen's codec, and the generation.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, soundfile as sf, soxr, torch
import material as M

if __name__ == "__main__":
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    proc = AutoProcessor.from_pretrained("facebook/musicgen-small"); m = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small").to("mps").eval()
    SR = 32000; made = 0
    ids = [int(p.stem) for p in sorted((M.DATA / "final" / "conv_crunch").glob("*.wav"), key=lambda p: int(p.stem)) if sf.info(p).duration > 28.2]
    np.random.default_rng(M.SEED).shuffle(ids)
    for i in ids[:40]:
        dirs = {k: M.DATA / "final_gen" / k for k in ("human", "codec32", "generated")}
        for d in dirs.values(): d.mkdir(parents=True, exist_ok=True)
        if (dirs["generated"] / f"{i}.wav").exists(): continue
        x = soxr.resample(M.clip("conv_crunch", i), M.SR, SR, quality="VHQ"); x = x / max(1, np.abs(x).max() / 0.95)
        prompt, truth = x[: 8 * SR], x[8 * SR: 28 * SR]; torch.manual_seed(i)
        with torch.no_grad():
            inp = proc(audio=prompt, sampling_rate=SR, text=["electric guitar"], padding=True, return_tensors="pt").to("mps")
            gen = m.generate(**inp, do_sample=True, guidance_scale=3.0, max_new_tokens=1000)[0, 0].cpu().numpy()[8 * SR:]
            cod = m.audio_encoder(torch.from_numpy(truth.copy())[None, None].to("mps")).audio_values[0, 0].cpu().numpy()[: len(truth)]
        for k, y in (("human", truth), ("codec32", cod), ("generated", gen[: 20 * SR])):
            sf.write(dirs[k] / f"{i}.wav", M.normalise(soxr.resample(y.astype(np.float32), SR, M.SR, quality="VHQ")), M.SR, subtype="FLOAT")
        made += 1
        if made % 5 == 0: print(f"musicgen {made}/40", flush=True)
    print("musicgen DONE", flush=True)
