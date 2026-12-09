"""Score a post-filter checkpoint on v5hu from cached CPU candidates (no big network is rerun) and compare it with the current P2.

Input  (dir V5): v5hu_int16.npy [400,2,48000] (noisy, clean int16), v5hu_samples.csv, v5hu_cands_cpu.npz (z11a, mpdns, zip float32,
                 exactly what p2_fusion.enhance feeds to the post-filter), v5hu_baseline_perclip.csv (column p2_fix = current P2 with
                 the I01 level fix, peak 0.9 -> int16, scored with pesq 0.0.4 wb on CPU outputs).
Output : per-file PESQ of the checkpoint (peak 0.9 -> int16), mean over clips, mean over categories (equal weight per noise category),
         paired difference vs the baseline with a bootstrap 95% CI (all / odd / even clips), per-category differences.
usage  : python eval_post_v5hu.py <repo with src/nrc> <V5 dir> <post checkpoint .pt> <out csv> [workers]
Selection rule (I07): choose the checkpoint by the clip mean on v5hu; confirm on v4 even; do not use B in training."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pesq import pesq

REPO, V5, CKPT, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
W = int(sys.argv[5]) if len(sys.argv) > 5 else 4
sys.path.insert(0, f"{REPO}/src")
from nrc.models import postfilt  # noqa: E402


def sc(a):
    ref, y = a
    y = y * (0.9 / (np.abs(y).max() + 1e-12))
    pcm = np.clip(np.round(y * 32768), -32768, 32767)
    try:
        return pesq(16000, ref, pcm, "wb")
    except Exception:  # noqa: BLE001
        return np.nan


def main():
    arr = np.load(V5 / "v5hu_int16.npy", mmap_mode="r")
    meta = pd.read_csv(V5 / "v5hu_samples.csv")
    base = pd.read_csv(V5 / "v5hu_baseline_perclip.csv")
    c = np.load(V5 / "v5hu_cands_cpu.npz")
    model = postfilt.load(CKPT)
    ys = []
    for i in range(len(arr)):
        x = np.asarray(arr[i, 0], np.float64) / 32768.0
        ys.append(postfilt.enhance(model, x, [c["z11a"][i].astype(np.float64), c["mpdns"][i].astype(np.float64),
                                              c["zip"][i].astype(np.float64)]))
    refs = [np.asarray(arr[i, 1], np.float64) for i in range(len(arr))]
    with Pool(W) as p:
        s = np.array(p.map(sc, list(zip(refs, ys)), chunksize=8))
    d = meta.copy()
    d["cat"] = d.noise_group.str.split(":").str[0]
    d["new"], d["base"] = s, base.p2_fix.values
    d["diff"] = d.new - d.base
    d.to_csv(OUT, index=False)
    rng = np.random.default_rng(0)

    def ci(x):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return f"{x.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
    print(f"checkpoint {CKPT}")
    print(f"clip mean: new {d.new.mean():.4f}  baseline {d.base.mean():.4f}")
    print(f"category-balanced mean: new {d.groupby('cat').new.mean().mean():.4f}  baseline {d.groupby('cat').base.mean().mean():.4f}")
    print("paired diff (new - baseline), all 400 :", ci(d['diff']))
    print("  odd clips                           :", ci(d['diff'][d.idx % 2 == 1]))
    print("  even clips                          :", ci(d['diff'][d.idx % 2 == 0]))
    for k, g in d.groupby("cat"):
        print(f"  {k:12s} n={len(g):3d} {ci(g['diff'])}")


if __name__ == "__main__":
    main()
