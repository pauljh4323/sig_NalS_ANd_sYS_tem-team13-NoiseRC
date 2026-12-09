"""P2 (as saved, level untouched) and z11a (rms_norm float) on an int16 eval set [N,2,48000] (row 0 = noisy), CPU only.
usage: run_p2_set.py REPO NPY OUTDIR shard nsh   -> OUTDIR/p2_idx{shard}.npy, p2_out{shard}.npy, z11a_out{shard}.npy (float32)"""
import sys
import time

import numpy as np
import torch

REPO, NPY, OUT, shard, nsh = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, REPO)
torch.set_num_threads(2)
from src.nrc.methods import gru_mask, p2_fusion  # noqa: E402

arr = np.load(NPY, mmap_mode="r")
mine = list(range(shard, len(arr), nsh))
p2_fusion.load_all("weights/gru_v8p2z11a.pt", "weights/post_p2.pt", "weights/mpsenet_dns.pt", "weights/zipenhancer.pt")
torch.set_num_threads(2)  # load_all -> _post() sets min(4, cpu_count); 6 shards x 4 would oversubscribe 12 cores
p2, z = [], []
t0 = time.time()
for n, i in enumerate(mine):
    x = np.asarray(arr[i, 0], np.float64) / 32768.0
    p2.append(np.asarray(p2_fusion.enhance(x), np.float64).astype(np.float32))
    z.append(gru_mask.enhance(x, 16000, weights="weights/gru_v8p2z11a.pt", device="cpu", level_norm=True,
                              level_mode="rms_norm", target_rms=0.079130).astype(np.float32))
    if n % 5 == 0:
        print(shard, n, len(mine), round(time.time() - t0), flush=True)
np.save(f"{OUT}/p2_idx{shard}.npy", np.array(mine))
np.save(f"{OUT}/p2_out{shard}.npy", np.stack(p2))
np.save(f"{OUT}/z11a_out{shard}.npy", np.stack(z))
print("DONE", shard, flush=True)
