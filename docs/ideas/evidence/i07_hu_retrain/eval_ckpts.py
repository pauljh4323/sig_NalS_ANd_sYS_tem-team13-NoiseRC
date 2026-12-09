"""Score post-filter checkpoints on an eval set from cached CPU candidates (CPU post-filter -> peak 0.9 -> int16 -> pesq 0.0.4 wb).
  set v5hu : <dir>/v5hu_int16.npy-like arrays [N,2,48000] (noisy, clean int16) + cands [N,3,48000] float32 (z11a, mpdns, zip).
  baseline : current P2 + level fix per-clip scores (column p2_fix) -> paired difference + bootstrap 95% CI.
usage: python eval_ckpts.py <repo> <int16.npy> <cands.npz|npy> <baseline csv|-> <out csv> <workers> ckpt1.pt ckpt2.pt ...
Writes one row per (checkpoint, clip) to <out csv>; prints a summary per checkpoint (clip mean, category-balanced mean, paired diff)."""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from pesq import pesq

REPO, ARR, CAND, BASE, OUT, W = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
CKPTS = sys.argv[7:]
sys.path.insert(0, REPO)
_M = {}


def job(a):
    ck, i = a
    import torch
    from src.nrc.models import postfilt
    torch.set_num_threads(1)
    if ck not in _M:
        _M[ck] = postfilt.load(ck)
    arr = np.load(ARR, mmap_mode="r")
    c = np.load(CAND, mmap_mode="r")
    cands = c["cands"] if hasattr(c, "files") else c
    x = np.asarray(arr[i, 0], np.float64) / 32768.0
    cl = np.asarray(arr[i, 1], np.float64)
    ys = postfilt.enhance(_M[ck], x, [np.asarray(cands[i, k], np.float64) for k in range(3)])
    ys = ys * (0.9 / (np.abs(ys).max() + 1e-12))
    pcm = np.clip(np.round(ys * 32768), -32768, 32767)
    try:
        return ck, i, pesq(16000, cl, pcm, "wb")
    except Exception:  # noqa: BLE001
        return ck, i, np.nan


def ci(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


if __name__ == "__main__":
    n = len(np.load(ARR, mmap_mode="r"))
    with Pool(W) as p:
        res = p.map(job, [(ck, i) for ck in CKPTS for i in range(n)], chunksize=10)
    d = pd.DataFrame(res, columns=["ckpt", "i", "pesq"])
    d.to_csv(OUT, index=False)
    base = pd.read_csv(BASE) if BASE != "-" else None
    rng = np.random.default_rng(0)
    for ck in CKPTS:
        s = d[d.ckpt == ck].sort_values("i").pesq.values
        line = f"{ck}: mean {np.nanmean(s):.4f}"
        if base is not None:
            diff = s - base.p2_fix.values[:n]
            m, lo, hi = ci(diff, rng)
            line += f" | vs P2+fix {m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        print(line, flush=True)
