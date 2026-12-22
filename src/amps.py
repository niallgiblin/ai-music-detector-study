"""Conventional (non-neural) amp sim, scripted with pedalboard at 48 kHz.

Emissary is an Intel-only plugin, so this module must run under .venv-x86.
Cypress TT-15 was tried for the crunch tone and rejected: its output equalled its input exactly
(probably not activated), which would have turned that control into dry guitar.
"""
import numpy as np, pedalboard as pb

SR = 48000
VST = "/Library/Audio/Plug-Ins/VST3/"
SETTINGS = {
    "clean":  ("Emissary.vst3", dict(channel=0.0, clean_gain=0.35, clean_volume=0.5)),
    "crunch": ("Emissary.vst3", dict(channel=0.0, clean_gain=1.0, clean_volume=0.5)),
    "high":   ("Emissary.vst3", dict(channel=1.0, lead_gain=0.6, lead_volume=0.5)),
}


def load(name):
    plug, params = SETTINGS[name]
    v = pb.load_plugin(VST + plug)
    for k, x in params.items():
        setattr(v, k, x)
    return v


def render(v, x):
    """Mono in, mono out (left), reset between files so no state leaks across tracks."""
    x = np.asarray(x, dtype=np.float32)
    y = v(np.vstack([x, x]), SR, reset=True)[0]
    if abs(np.corrcoef(x, y)[0, 1]) > 0.9999:
        raise RuntimeError("plugin is passing audio through unprocessed")
    return y
