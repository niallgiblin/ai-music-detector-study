"""Follow-up B: how much silence turns human music into 'AI' for the 120 s models, and does looping avoid it?"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import material as M, detectors as D, score

LENS = (15, 30, 60, 90, 110)


def prep(a):
    f, group = a
    x, sec = score.load_song(str(f), 120)
    if sec < 119: return None
    y = D.to_sonics_format(x)[0]; n = 120 * 16000; y = np.pad(y, (0, max(0, n - len(y))))[:n]; out = {"full": y}
    for s in LENS:
        c = y[(n - s * 16000) // 2:][: s * 16000]                   # middle s seconds
        out[f"pad_{s}"] = np.pad(c, (0, n - len(c))); out[f"loop_{s}"] = np.tile(c, int(np.ceil(n / len(c))))[:n]
    return f.stem, group, out


if __name__ == "__main__":
    files = [(f, "human") for f in sorted((M.DATA / "fma" / "test").glob("*.mp3"))[:80]] + [(f, "ai") for f in sorted((M.DATA / "sonics" / "test").glob("*.mp3"))[::3]]
    rows = []
    with ProcessPoolExecutor(2) as ex:
        for k in range(0, len(files), 8):
            for r in ex.map(prep, files[k:k + 8]):
                if r:
                    for v, x in r[2].items(): rows.append(dict(item=r[0], group=r[1], variant=v, **{d: float(D.spec_scores(d, x, "mps")[0]) for d in ("spec_a120", "spec_g120")}))
    d = pd.DataFrame(rows); d.to_csv(M.ROOT / "results" / "night_length.csv", index=False)
    t = (d.set_index(["group", "variant"])[["spec_a120", "spec_g120"]] > .5).groupby(level=[0, 1]).mean().unstack(0)
    print(d.groupby("group").item.nunique().to_dict()); print((100 * t).round(0).loc[["full"] + [f"{k}_{s}" for k in ("pad", "loop") for s in LENS]].to_string()); print("length DONE", flush=True)
