"""Follow-ups to the Splice pairs, added 28 Dec 2026 AFTER their result was seen. Exploratory: they explain the result, they do not replace it.

    sections   The planned repeat drops pairs whose original is flagged. That alone forces the originals to 0%, so chance changes can only look like increases.
               Two checks: (1) the same filter turned round (drop pairs whose *Variation* is flagged); (2) human against human: the first stretch of each
               original against its next stretch of the same length, where no AI is involved, with the same filter.
    average    Is there a regular pattern shared by all Variations that WhyFlagged does not know? The mean 5-16 kHz fingerprint of all 86, against the originals.
               Descriptive only: no detector or threshold is fitted on Splice audio (licence rule in STAGE_D_PROTOCOL.md).

    .venv/bin/python src/check_splice.py sections|average|summary
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import pathlib, sys
import numpy as np, pandas as pd, soundfile as sf
from scipy.ndimage import median_filter
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import material as M, detectors as D, pairs as P

R, S = ROOT / "results", M.DATA / "splice"
SPEC = ("spec_a5", "spec_g5", "spec_a120", "spec_g120")
files = lambda: sorted(p.name for p in (S / "variation").glob("*.wav") if (S / "original" / p.name).exists())
seconds = lambda p: sf.info(str(p)).duration


def spec(x44):
    m = D.to_sonics_format(M.normalise(P.loop_to(x44, 5 * M.SR)))[0]
    return {n + ("_mean" if n.endswith("5") else ""): float(D.spec_scores(n, P.loop_to(m, (5 if n.endswith("5") else 120) * 16000), "mps").mean()) for n in SPEC}


def sections():
    rows = []
    for f in files():
        n = int(round(seconds(S / "variation" / f) * M.SR)); x = P.load_mono_44k(S / "original" / f)[2]
        if len(x) < 1.9 * n: continue                                                    # needs a second stretch of (nearly) the same length
        n = min(n, len(x) // 2)
        for name, part in (("first", x[:n]), ("next", x[n:2 * n])): rows.append(dict(item=f[:-4], part=name, seconds=n / M.SR, **spec(part)))
    pd.DataFrame(rows).to_csv(R / "splice_check_sections.csv", index=False); print(len(rows) // 2, "loops")


def average():
    out, freqs = {}, None
    for side in ("original", "variation"):
        X = []
        for f in files():
            x = P.load_mono_44k(S / side / f)[2][: int(seconds(S / "variation" / f) * M.SR)]
            v, freqs = D.fingerprint(M.normalise(x), *D.BANDS["fourier_codec"]); X.append(v)
        out[side] = np.array(X)
    np.savez(M.DATA / "splice" / "fingerprints.npz", f=freqs, files=files(), **out)      # in data/, not in git
    pattern(out["original"], out["variation"], freqs)


def lines(m, freqs):
    """Narrow lines only: the mean fingerprint minus its running median over 150 Hz."""
    return m - median_filter(m, int(round(150 / (freqs[1] - freqs[0]))) | 1)


def strongest(m, freqs, n, apart=15):
    out = []
    for j in np.argsort(-m):
        if all(abs(freqs[j] - freqs[k]) > apart for k in out): out.append(j)
        if len(out) == n: return out


def pattern(O, V, freqs):
    """Lines picked on every second Variation, then measured on the other half and on the originals."""
    rng = np.random.default_rng(M.SEED); r = {}
    for name, X in (("original", O), ("variation", V)):
        c = [np.corrcoef(*(lines(X[i].mean(0), freqs) for i in np.array_split(rng.permutation(len(X)), 2)))[0, 1] for _ in range(50)]; r[name] = np.mean(c)
    pick = strongest(lines(V[::2].mean(0), freqs), freqs, 20); rest, orig = lines(V[1::2].mean(0), freqs), lines(O[1::2].mean(0), freqs)
    print(f"two halves agree on narrow lines: originals r = {r['original']:.2f}, Variations r = {r['variation']:.2f}")
    print(f"20 lines picked on half the Variations: {rest[pick].mean():.2f} dB in the other half, {orig[pick].mean():.2f} dB in the originals, {rest.mean():.2f} dB at any frequency")
    print("strongest lines, Hz:", *sorted(int(round(freqs[j])) for j in strongest(lines(V.mean(0), freqs), freqs, 26)))
    pd.DataFrame(dict(hz=freqs.round(2), original_db=lines(O.mean(0), freqs).round(4), variation_db=lines(V.mean(0), freqs).round(4))).to_csv(R / "splice_check_pattern.csv", index=False)


def mcn(before, after):
    b, c = int((after & ~before).sum()), int((~after & before).sum()); return f"{before.mean():.1%} -> {after.mean():.1%}  (+{b} / -{c}, p = {binomtest(b, b + c).pvalue if b + c else 1:.3f}, n = {len(before)})"


def summary():
    d = pd.read_csv(R / "scores_splice.csv"); d = d[d.context == "solo"]; s = pd.read_csv(R / "splice_check_sections.csv"); cols = [n + ("_mean" if n.endswith("5") else "") for n in SPEC]
    nine = cols + ["fourier_codec", "fourier_sonics", "cepstral_codec", "lofcz", "ast60"]; o, v = (d[d.side == k].set_index("item")[nine] > .5 for k in ("before", "after")); a, b = (s[s.part == k].set_index("item")[cols] > .5 for k in ("first", "next"))
    for c in cols:
        print(f"\n{c}\n  original vs Variation, all pairs                  {mcn(o[c], v.loc[o.index, c])}")
        k = ~o.any(axis=1); print(f"    dropping pairs with a flagged original (planned) {mcn(o[c][k], v[c][k])}")
        k = ~v.any(axis=1); print(f"    dropping pairs with a flagged Variation          {mcn(o[c][k], v[c][k])}")
        print(f"  human vs human: first vs next stretch              {mcn(a[c], b[c])}")
        k = ~a.any(axis=1); print(f"    dropping loops whose first stretch is flagged    {mcn(a[c][k], b[c][k])}")
        print(f"  next stretch vs Variation, same loops              {mcn(b[c], v.loc[b.index, c])}")


if __name__ == "__main__": dict(sections=sections, average=average, summary=summary)[sys.argv[1]]()
