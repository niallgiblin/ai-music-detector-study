"""Optional second opinion from the SONICS SpecTTTra models (Rahman et al. 2025, MIT licence). Nothing is bundled: the weights come from Hugging Face on first use.

    pip install "sonics @ git+https://github.com/awsaf49/sonics@9156ffa"
`scan --sonics` uses only the 5 s models: the 120 s ones pad short songs with silence, which is what gets human songs flagged. `explain` loops short songs instead and uses all four.
"""
import functools
import numpy as np
from scipy import signal


@functools.lru_cache(None)
def _model(name, seconds=5, device="cpu"):
    try: from sonics import HFAudioClassifier
    except ImportError: raise SystemExit("this needs the sonics package, see whyflagged/sonics_hook.py") from None
    return HFAudioClassifier.from_pretrained(f"awsaf49/sonics-spectttra-{name}-{seconds}s", strict=True).to(device).eval()


def score(x, sr):
    import torch
    g = int(np.gcd(sr, 16000)); y = signal.resample_poly(x.mean(1), 16000 // g, sr // g).astype(np.float32); n = 80000; y = np.tile(y, int(np.ceil(n / len(y)))) if len(y) < n else y; w = np.stack([y[i:i + n] for i in range(0, len(y) - n + 1, n)]); out = {}
    for name in ("alpha", "gamma"):
        with torch.no_grad(): p = np.concatenate([torch.sigmoid(_model(name)(torch.from_numpy(w[i:i + 8].copy()))).numpy().ravel() for i in range(0, len(w), 8)])
        out[name] = float((p > .5).mean())
    return out
