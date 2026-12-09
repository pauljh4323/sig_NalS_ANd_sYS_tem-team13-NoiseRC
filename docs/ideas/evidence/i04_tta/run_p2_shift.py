"""P2 (teammate's p2_fusion.enhance, promote/r2-post-p2) with circular input shifts. usage: run_p2_shift.py REPO R shard nsh set shifts
set = rest  (the 118 v4 clips that overlap the team pool, shift list should be 0) or clean (the 482 team-pool-free clips)
Output y is rolled back by the same shift. float32 per (set, shift, shard)."""
import sys, time, numpy as np, pandas as pd, torch

REPO, R, shard, nsh, which = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
shifts = [int(s) for s in sys.argv[6].split(",")]
sys.path.insert(0, REPO)
torch.set_num_threads(2)
from src.nrc.methods import p2_fusion  # noqa: E402

arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
fl = fl[fl.set == "v4"].reset_index(drop=True)
idx = fl.idx[fl.clean_for_team].values if which == "clean" else fl.idx[~fl.clean_for_team].values
mine = list(range(shard, len(idx), nsh))
p2_fusion.load_all("weights/gru_v8p2z11a.pt", "weights/post_p2.pt", "weights/mpsenet_dns.pt", "weights/zipenhancer.pt")
torch.set_num_threads(2)  # load_all -> _post() sets min(4, cpu_count) threads; 6 shards x 4 would oversubscribe 12 cores
outs = {s: [] for s in shifts}
t0 = time.time()
for n, j in enumerate(mine):
    x = arr[idx[j], 0].astype(np.float64) / 32768.0
    for s in shifts:
        y = np.asarray(p2_fusion.enhance(np.roll(x, s)), np.float64)
        outs[s].append(np.roll(y, -s).astype(np.float32))
    if n % 5 == 0:
        print(which, shard, n, len(mine), round(time.time() - t0), flush=True)
for s in shifts:
    np.save(f"{R}/31_err_tta/p2_{which}_s{s}_idx{shard}.npy", idx[mine])
    np.save(f"{R}/31_err_tta/p2_{which}_s{s}_out{shard}.npy", np.stack(outs[s]))
print("DONE", which, shard, flush=True)
