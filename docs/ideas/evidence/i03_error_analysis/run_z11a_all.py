"""z11a (teammate's gru_mask.enhance, rms_norm, float) on all 600 v4 clips; row i = v4 index i."""
import sys, numpy as np, torch

REPO, R = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO)
torch.set_num_threads(1)
from src.nrc.methods import gru_mask  # noqa: E402

arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
out = np.zeros((len(arr), 48000), np.float32)
for i in range(len(arr)):
    x = arr[i, 0].astype(np.float64) / 32768.0
    out[i] = gru_mask.enhance(x, 16000, weights="weights/gru_v8p2z11a.pt", device="cpu", level_norm=True,
                              level_mode="rms_norm", target_rms=0.079130)
    if i % 50 == 0:
        print(i, flush=True)
np.save(f"{R}/31_err_tta/z11a_all600.npy", out)
print("DONE", flush=True)
