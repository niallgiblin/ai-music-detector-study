"""Does zero-padding alone make human music look like AI to the 120 s models? Same songs, whole vs cut to 30 s and padded."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy import stats
import material as M, detectors as D, score


def prep(f):
    x, sec = score.load_song(str(f), 120)
    return (f.stem, D.to_sonics_format(x)[0], D.to_sonics_format(x[45 * M.SR: 75 * M.SR])[0]) if sec >= 119 else None


if __name__ == "__main__":
    files = sorted((M.DATA / "fma" / "test").glob("*.mp3"))[:60]; rows = []
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(prep, files, chunksize=4):
            if r: rows.append(dict(item=r[0], **{f"{d}_{k}": float(D.spec_scores(d, x, "mps")[0]) for d in ("spec_a120", "spec_g120") for k, x in (("full", r[1]), ("padded", r[2]))}))
    d = pd.DataFrame(rows); d.to_csv(M.ROOT / "results" / "check_padding.csv", index=False)
    for k in ("spec_a120", "spec_g120"):
        a, b = d[k + "_full"] > .5, d[k + "_padded"] > .5
        print(f"{k}: n={len(d)} human songs flagged: whole {a.mean():.0%}, 30 s zero-padded {b.mean():.0%}, McNemar p={stats.binomtest(int((b & ~a).sum()), max(1, int((a ^ b).sum()))).pvalue:.2g}")
