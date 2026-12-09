"""CPU candidate outputs of P2 on an int16 eval set [N,2,48000] (row 0 = noisy): z11a (rms_norm float), MP-SENet DNS and
ZipEnhancer base (both 16-bit quantised, as p2_fusion.enhance feeds them to the post-filter). With these three arrays a
post-filter checkpoint can be scored on the set without rerunning the three big networks.
usage: run_cands_set.py REPO NPY OUTDIR shard nsh  -> OUTDIR/cand_idx{s}.npy, cand_z{s}.npy (float32), cand_m{s}.npy, cand_q{s}.npy (float32, exact int16 grid)
After the last shard: check that postfilt.enhance(post_p2, x, [z, m, q]) equals the cached P2 output (p2_out{s}.npy)."""
import sys
import time

import numpy as np
import torch

REPO, NPY, OUT, shard, nsh = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, REPO)
torch.set_num_threads(2)
from src.nrc.ext import mpsenet, zipenhancer  # noqa: E402
from src.nrc.methods import gru_mask  # noqa: E402

arr = np.load(NPY, mmap_mode="r")
mine = list(range(shard, len(arr), nsh))
mp_w, zip_w = f"{REPO}/weights/mpsenet_dns.pt", f"{REPO}/weights/zipenhancer.pt"
mpsenet.load(mp_w)
zipenhancer.load(zip_w)
torch.set_num_threads(2)
Z, M, Q = [], [], []
t0 = time.time()
for n, i in enumerate(mine):
    x = np.asarray(arr[i, 0], np.float64) / 32768.0
    Z.append(gru_mask.enhance(x, 16000, weights=f"{REPO}/weights/gru_v8p2z11a.pt", device="cpu", level_norm=True,
                              level_mode="rms_norm", target_rms=0.079130).astype(np.float32))
    M.append(np.asarray(mpsenet.enhance(x, mp_w, quantize=True), np.float64).astype(np.float32))
    Q.append(np.asarray(zipenhancer.enhance(x, zip_w, quantize=True), np.float64).astype(np.float32))
    if n % 5 == 0:
        print(shard, n, len(mine), round(time.time() - t0), flush=True)
np.save(f"{OUT}/cand_idx{shard}.npy", np.array(mine))
np.save(f"{OUT}/cand_z{shard}.npy", np.stack(Z))
np.save(f"{OUT}/cand_m{shard}.npy", np.stack(M))
np.save(f"{OUT}/cand_q{shard}.npy", np.stack(Q))
print("DONE", shard, flush=True)
