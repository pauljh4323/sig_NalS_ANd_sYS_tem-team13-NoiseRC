
import sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/content/team_p2")
ARR = "/content/v5/v5hu_int16.npy"; CAND = "/content/v5/v5hu_cands_cpu.npy"
_M = {}
def _post(a):
    ck, i, arr, cand = a
    import torch
    from src.nrc.models import postfilt
    torch.set_num_threads(1)
    if ck not in _M: _M[ck] = postfilt.load(ck)
    A = np.load(arr, mmap_mode="r"); C = np.load(cand, mmap_mode="r")
    x = np.asarray(A[i, 0], np.float64) / 32768.0
    return postfilt.enhance(_M[ck], x, [np.asarray(C[i, k], np.float64) for k in range(3)]).astype(np.float32)
def post_outputs(ck, arr=ARR, cand=CAND, workers=5):
    n = len(np.load(arr, mmap_mode="r"))
    with Pool(workers) as p:
        return np.stack(p.map(_post, [(ck, i, arr, cand) for i in range(n)], chunksize=8))
def _sc(a):
    from pesq import pesq
    ref, y = a
    y = np.asarray(y, np.float64); y = y * (0.9 / (np.abs(y).max() + 1e-12))
    pcm = np.clip(np.round(y * 32768), -32768, 32767)
    try: return pesq(16000, ref, pcm, "wb")
    except Exception: return np.nan
def score(outs, arr=ARR, workers=5):
    A = np.load(arr, mmap_mode="r")
    with Pool(workers) as p:
        return np.array(p.map(_sc, [(np.asarray(A[i, 1], np.float64), outs[i]) for i in range(len(outs))], chunksize=8))
def ci(x, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; r = np.random.default_rng(seed)
    b = [x[r.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return f"{x.mean():+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}]"
