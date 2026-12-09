"""ZipEnhancer-base (teammate's vendored copy, quantize=True as in P2) on v4-clean 482 clips; float outputs cached per shard."""
import sys, time, numpy as np, pandas as pd, torch

REPO, R, shard, nsh = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, REPO)
torch.set_num_threads(2)
from src.nrc.ext import zipenhancer  # noqa: E402

arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
fl = fl[fl.set == "v4"].reset_index(drop=True)
cl = fl.idx[fl.clean_for_team].values
mine = list(range(shard, len(cl), nsh))
outs, t0 = [], time.time()
for n, j in enumerate(mine):
    x = arr[cl[j], 0].astype(np.float64) / 32768.0
    outs.append(np.asarray(zipenhancer.enhance(x, f"{REPO}/weights/zipenhancer.pt", quantize=True), np.float64).astype(np.float32))
    if n % 5 == 0:
        print(shard, n, len(mine), round(time.time() - t0), flush=True)
np.save(f"{R}/30_cands/zipbase_idx{shard}.npy", np.array(mine))
np.save(f"{R}/30_cands/zipbase_out{shard}.npy", np.stack(outs))
print("DONE", shard, flush=True)
