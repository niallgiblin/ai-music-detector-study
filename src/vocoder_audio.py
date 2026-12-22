"""Render the vocoder conditions of bench_vocoders.py once and keep them: data/stage_a_vocoders/<cond>/<track>.wav (24 kHz).

    python src/vocoder_audio.py human_24k|encodec_24k|vocos_encodec_24k|vocos_mel_24k      (one process each, side by side)
"""
import sys, numpy as np, soundfile as sf, soxr, torch
import material as M, score as SC

OUT = M.DATA / "stage_a_vocoders"

if __name__ == "__main__":
    cond = sys.argv[1]; (OUT / cond).mkdir(parents=True, exist_ok=True); torch.set_num_threads(2)
    if cond == "encodec_24k":
        from transformers import EncodecModel
        m = EncodecModel.from_pretrained("facebook/encodec_24khz").to("mps").eval(); f = lambda x: m(torch.from_numpy(x)[None, None].to("mps"), bandwidth=12.0).audio_values[0, 0].cpu().numpy()
    elif cond.startswith("vocos"):
        from vocos import Vocos
        torch.backends.mkldnn.enabled = False
        m = Vocos.from_pretrained("charactr/vocos-encodec-24khz" if "encodec" in cond else "charactr/vocos-mel-24khz").eval(); kw = dict(bandwidth_id=torch.tensor([3])) if "encodec" in cond else {}
        f = lambda x: m(torch.from_numpy(x)[None], **kw)[0].numpy()
    else: f = lambda x: x
    for p in sorted((M.DATA / "fma/test").glob("*.mp3"))[:60]:
        o = OUT / cond / f"{p.stem}.wav"
        if o.exists(): continue
        x = M.normalise(soxr.resample(SC.load_song(str(p), 15)[0], M.SR, 24000, quality="VHQ"))
        with torch.no_grad(): sf.write(o, M.normalise(f(x)[: len(x)]), 24000, subtype="FLOAT")
    print(cond, "DONE", len(list((OUT / cond).glob("*.wav"))))
