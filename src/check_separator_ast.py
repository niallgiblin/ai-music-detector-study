"""Follow-up to the `sep` set, added after its result was seen: the 60 s transformer flagged HTDemucs backing tracks in 9 of 49 songs and the true backing in none. Does that repeat?

    new_songs   MUSDB *training* songs, otherwise the same steps: the 30 s with most singing, looped to 60 s. HTDemucs learned from these songs, so its stems may be cleaner than usual.
    longer      the 49 test songs again, 60 s of audio without a loop
Decided beforehand: confirmed if `new_songs` shows an increase with McNemar p < .05. Writes results/stage_b/check_separator_ast.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import time
import numpy as np, pandas as pd, soundfile as sf, soxr
import material as M, analyse as A, stage_b_material as S, stage_b_score as Q


def score(x): x = soxr.resample(M.normalise(x), M.SR, 16000, quality="VHQ"); n = 960000; i = max(0, (len(x) - n) // 2); return Q.ast60(Q.loop(x, n)[i: i + n].astype(np.float32))


def separate(m, song):
    import torch; from demucs.apply import apply_model
    a = {}
    for s in ("drums", "bass", "vocals"):
        raw = (M.DATA / "musdb_train" / song / f"{s}.wav").read_bytes(); at = raw.index(b"data") + 8; x = np.frombuffer(raw[at: at + (len(raw) - at) // 4 * 4], "<i2").reshape(-1, 2)[20 * M.SR: 140 * M.SR] / 32768; a[s] = np.pad(x, ((0, 120 * M.SR - len(x)), (0, 0))).T.astype(np.float32)
    v = a["vocals"].mean(0); i = int(np.convolve((v.reshape(-1, M.SR) ** 2).mean(1), np.ones(30), "valid").argmax()) * M.SR; a = {k: x[:, i: i + 30 * M.SR] for k, x in a.items()}
    mix = torch.from_numpy(sum(a.values())); r = mix.mean(0); z = (mix - r.mean()) / r.std()
    with torch.no_grad(): e = dict(zip(m.sources, (apply_model(m, z[None], device="mps", split=True, overlap=.25, shifts=0)[0] * r.std() + r.mean()).cpu().numpy()))
    return dict(true_vocals=a["vocals"], htdemucs_vocals=e["vocals"], true_novocals=a["drums"] + a["bass"], htdemucs_novocals=e["drums"] + e["bass"] + e["other"])


if __name__ == "__main__":
    from demucs.pretrained import get_model
    t = time.time(); m = get_model("htdemucs").eval(); rows = []
    for song in M.songs("musdb_train"):
        rows += [dict(test="new_songs", song=song, cond=c, ast60=score(x.mean(0))) for c, x in separate(m, song).items()]
        if len(rows) % 80 == 0: print(len(rows), f"{time.time() - t:.0f}s", flush=True)
    for song in M.songs():
        for c in ("true_vocals", "sep_vocals", "true_novocals", "sep_novocals"): rows.append(dict(test="longer", song=song, cond=c.replace("sep_", "htdemucs_"), ast60=score(sf.read(M.DATA / "final_demucs" / song / f"{c}.wav", dtype="float32")[0])))
    d = pd.DataFrame(rows); d.to_csv(M.ROOT / "results/stage_b/check_separator_ast.csv", index=False)
    for w in ("new_songs", "longer"):
        for part in ("novocals", "vocals"):
            p = d[d.test == w].pivot(index="song", columns="cond", values="ast60"); q = A.compare(p[f"htdemucs_{part}"].values, p[f"true_{part}"].values, .5, np.random.default_rng(M.SEED), 1); print(w, part, len(p), {k: round(float(q[k]), 4) for k in ("ctrl_rate", "test_rate", "diff", "lo", "hi", "p_mcnemar")})
    print(f"{time.time() - t:.0f}s")
