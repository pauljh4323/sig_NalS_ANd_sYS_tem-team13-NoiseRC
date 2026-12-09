"""Is the GPU-vs-CPU PESQ gap a GPU error or PESQ instability? Add +-3 LSB uniform noise to the CACHED CPU P2 output
(peak 0.9 -> int16) of the clips where GPU and CPU disagreed, 8 seeds, and look at the PESQ spread."""
import sys
import numpy as np, pandas as pd
from pesq import pesq
RES = sys.argv[1]
arr = np.load(f"{RES}/12_ood_v4/ood_int16.npy")
fl = pd.read_csv(f"{RES}/22_clean_subsets/clean_for_team_z10.csv"); fl = fl[fl.set == "v4"].reset_index(drop=True)
cl = fl.idx[fl.clean_for_team].values
cpu = {}
for s in range(4):
    for j, o in zip(np.load(f"{RES}/29_p2_v4/p2_idx{s}.npy"), np.load(f"{RES}/29_p2_v4/p2_out{s}.npy")):
        cpu[int(cl[j])] = o.astype(np.float64)
def sc(c, y):
    y = y * (0.9 / np.abs(y).max()); return pesq(16000, c.astype(np.float64), np.clip(np.round(y * 32768), -32768, 32767), "wb")
print("v4_idx  base   spread(min..max over 8 seeds, +-3 LSB noise)  std")
for i in (21, 35, 9, 29, 27, 13):
    y = cpu[i]; base = sc(arr[i, 1], y); v = []
    for k in range(8):
        r = np.random.default_rng(k)
        v.append(sc(arr[i, 1], y + r.uniform(-3, 3, y.size) / 32768 * (np.abs(y).max() * 0 + 1)))
    print(f"{i:5d}  {base:.3f}  {min(v):.3f}..{max(v):.3f}  std {np.std(v):.4f}")
