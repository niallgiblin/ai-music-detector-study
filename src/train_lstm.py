"""Fit an LSTM copy of each Emissary setting: the model type of GuitarML Proteus and AIDA-X (one LSTM layer, one linear layer, dry signal added).

    python src/train_lstm.py <tone> cpu|mps <minutes> [look-ahead samples] [--test] [--from=<tone>: start from that copy's weights]        writes data/stage_b/lstm/<tone>.pt
Same training signal and target as the NAM copies in train_nam.py.
"""
import sys, time, json
import numpy as np, soundfile as sf, torch
import material as M

torch.backends.mkldnn.enabled = False                              # oneDNN's LSTM fails on Apple CPUs: "could not create a primitive"
OUT = M.DATA / "stage_b" / "lstm"; HIDDEN, SEQ, WARM, SEG, BATCH = 40, 1024 * 17, 1024, 1024, 40


class Amp(torch.nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__(); self.rnn = torch.nn.LSTM(1, hidden, batch_first=True); self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        h, state = self.rnn(x, state); return self.out(h) + x, state


def esr(y, t): return ((y - t) ** 2).sum() / (t ** 2).sum()


def fit(tone, dev, minutes=6.0, look=0, save=True, start=None):
    """Truncated back-propagation as in the GuitarML trainer: long sequences, state carried on, one update every 1024 samples.
    `look`: the target is delayed by this many samples, for amps whose anti-aliasing filters respond slightly before the input; rendering undoes it."""
    x = sf.read(M.DATA / "nam_input/input.wav", dtype="float32")[0]; t = sf.read(M.DATA / f"nam_input/target_{tone}.wav", dtype="float32")[0]; t = t if t.ndim == 1 else t[:, 0]
    n = min(len(x), len(t)); x, t = x[:n], np.r_[np.zeros(look, np.float32), t[: n - look]]; g = float(np.abs(t).max()); t = t / g; cut = n - 9 * 48000       # NAM's signal ends with its validation passage
    X, T = torch.from_numpy(x), torch.from_numpy(t); torch.manual_seed(0); m = Amp().to(dev); start and m.load_state_dict(torch.load(OUT / f"{start}.pt", weights_only=True)["state"]); opt = torch.optim.Adam(m.parameters(), 5e-3); t0 = time.time(); step, best = 0, (9.0, None); pre = lambda z: z[:, 1:] - .85 * z[:, :-1]
    while (spent := (time.time() - t0) / 60 / minutes) < 1:
        i = torch.randint(0, cut - SEQ, (BATCH,)); b = torch.stack([X[k:k + SEQ] for k in i])[..., None].to(dev); y = torch.stack([T[k:k + SEQ] for k in i])[..., None].to(dev)
        with torch.no_grad(): _, s = m(b[:, :WARM])
        for q in opt.param_groups: q["lr"] = 5e-3 * (.01 + .99 * .5 * (1 + np.cos(np.pi * spent)))
        for j in range(WARM, SEQ - SEG + 1, SEG):
            p, s = m(b[:, j:j + SEG], s); s = tuple(z.detach() for z in s); q = y[:, j:j + SEG]; loss = esr(pre(p), pre(q)) + esr(p, q)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); step += 1
            if step % 400 == 0:
                with torch.no_grad(): v = m(X[cut:][None, :, None].to(dev))[0][0, :, 0].cpu()
                e = float(esr(v[4800:], T[cut + 4800:]))
                if e < best[0]: best = (e, {k: z.detach().cpu().clone() for k, z in m.state_dict().items()})
                if step % 1200 == 0: print(tone, "look", look, step, f"val ESR {e:.4f} best {best[0]:.4f} {time.time() - t0:.0f}s", flush=True)
    if save: OUT.mkdir(parents=True, exist_ok=True); torch.save(dict(state=best[1], gain=g, esr=best[0], hidden=HIDDEN, look=look), OUT / f"{tone}.pt")
    print("TRAINED", tone, "look", look, "ESR", round(best[0], 5), "steps", step, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv; torch.set_num_threads(1); fit(a[1], a[2], float(a[3]), int(a[4]) if len(a) > 4 else 0, save="--test" not in a, start=next((q[7:] for q in a if q.startswith("--from=")), None))
