"""Optional second opinion from the SONICS SpecTTTra models (Rahman et al. 2025, MIT licence). Nothing is bundled: the weights come from Hugging Face on first use.

    pip install "sonics @ git+https://github.com/awsaf49/sonics@9156ffa"
`scan --sonics` uses the 5 s models with the same loudness normalisation, MP3 format (when ffmpeg is installed) and mean-probability scoring as `explain`, so both commands agree.
"""
import functools, shutil
import numpy as np
from scipy import signal


@functools.lru_cache(None)
def _model(name, seconds=5, device="cpu"):
    try: from sonics import HFAudioClassifier
    except ImportError: raise SystemExit("this needs the sonics package, see whyflagged/sonics_hook.py") from None
    return HFAudioClassifier.from_pretrained(f"awsaf49/sonics-spectttra-{name}-{seconds}s", strict=True).to(device).eval()


def score(x, sr):
    import torch
    from . import explain as E
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    g = int(np.gcd(sr, 16000)); y = signal.resample_poly(x.mean(1), 16000 // g, sr // g).astype(np.float32)
    a, b = E.crop(len(y)); y = y[a:b]
    try: y = E.even(y)
    except ValueError: return {"alpha": 0.0, "gamma": 0.0}
    if shutil.which("ffmpeg"): y = E.mp3(y)
    n = 80000; y = E.fit(y, max(len(y), n)); w = np.stack([y[i:i + n] for i in range(0, len(y) - n + 1, n)]); out = {}
    for name in ("alpha", "gamma"):
        with torch.no_grad(): p = np.concatenate([torch.sigmoid(_model(name, 5, dev)(torch.from_numpy(w[i:i + 16].copy()).to(dev))).float().cpu().numpy().ravel() for i in range(0, len(w), 16)])
        out[name] = float(p.mean())
    return out
