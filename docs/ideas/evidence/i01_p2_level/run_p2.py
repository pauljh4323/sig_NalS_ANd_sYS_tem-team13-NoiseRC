"""Run the teammate's P2 (p2_fusion.enhance, branch promote/r2-post-p2) on v4-clean 482 clips; cache float outputs."""
import sys, os, numpy as np, pandas as pd, time, torch

REPO, R, shard, nsh = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, REPO)
torch.set_num_threads(2)
from src.nrc.methods import p2_fusion  # noqa: E402

arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
fl = fl[fl.set == "v4"].reset_index(drop=True)
cl = fl.idx[fl.clean_for_team].values
mine = list(range(shard, len(cl), nsh))
p2_fusion.load_all("weights/gru_v8p2z11a.pt", "weights/post_p2.pt", "weights/mpsenet_dns.pt", "weights/zipenhancer.pt")
outs, t0 = [], time.time()
for n, j in enumerate(mine):
    x = arr[cl[j], 0].astype(np.float64) / 32768.0
    outs.append(np.asarray(p2_fusion.enhance(x), np.float64).astype(np.float32))
    if n % 5 == 0:
        print(shard, n, len(mine), round(time.time() - t0), flush=True)
np.save(f"{R}/29_p2_v4/p2_idx{shard}.npy", np.array(mine))
np.save(f"{R}/29_p2_v4/p2_out{shard}.npy", np.stack(outs))
print("DONE", shard, flush=True)
