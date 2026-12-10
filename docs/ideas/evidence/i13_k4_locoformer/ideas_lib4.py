
import sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/content/team_p2")
_M = {}
def _post(a):
    ck, i, arr, cand = a
    import torch
    from src.nrc.models import postfilt
    torch.set_num_threads(1)
    if ck not in _M: _M[ck] = postfilt.load(ck)
    A = np.load(arr, mmap_mode="r"); C = np.load(cand, mmap_mode="r")
    x = np.asarray(A[i, 0], np.float64) / 32768.0
    return postfilt.enhance(_M[ck], x, [np.asarray(C[i, k], np.float64) for k in range(C.shape[1])]).astype(np.float32)
def post_outputs(ck, arr, cand, workers=5):
    n = len(np.load(arr, mmap_mode="r"))
    with Pool(workers) as p: return np.stack(p.map(_post, [(ck, i, arr, cand) for i in range(n)], chunksize=8))
