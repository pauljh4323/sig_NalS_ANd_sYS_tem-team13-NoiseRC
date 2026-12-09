"""Non-circular shift variant of the P2 TTA check: prepend s zeros, run P2, drop the first s output samples (no wrap-around seam).
usage: run_p2_pad.py REPO R shard nsh shift  (same clip subset as run_p2_shift.py with nsh=48)"""
import sys, time, numpy as np, pandas as pd, torch

REPO, R, shard, nsh, s = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, REPO)
torch.set_num_threads(2)
from src.nrc.methods import p2_fusion  # noqa: E402

arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
fl = fl[fl.set == "v4"].reset_index(drop=True)
idx = fl.idx[fl.clean_for_team].values
mine = list(range(shard, len(idx), nsh))
p2_fusion.load_all("weights/gru_v8p2z11a.pt", "weights/post_p2.pt", "weights/mpsenet_dns.pt", "weights/zipenhancer.pt")
torch.set_num_threads(2)
outs = []
for j in mine:
    x = arr[idx[j], 0].astype(np.float64) / 32768.0
    y = np.asarray(p2_fusion.enhance(np.concatenate([np.zeros(s), x])), np.float64)[s:]
    outs.append(y.astype(np.float32))
np.save(f"{R}/31_err_tta/p2_pad{s}_idx{shard}.npy", idx[mine])
np.save(f"{R}/31_err_tta/p2_pad{s}_out{shard}.npy", np.stack(outs))
print("DONE", shard, flush=True)
