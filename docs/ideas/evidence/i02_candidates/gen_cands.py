"""Candidate outputs (float32, no TTA, model's own level) on v4-clean 482 for our MP-SENet checkpoints. usage: gen_cands.py C name=ckpt ..."""
import sys, numpy as np, pandas as pd, torch

C = sys.argv[1]
R = f"{C}/results"
sys.path.insert(0, f"{C}/../submission")
import infer  # noqa: E402  (load_model / enhance of the submission folder)

arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
fl = fl[fl.set == "v4"].reset_index(drop=True)
cl = fl.idx[fl.clean_for_team].values
noisy = arr[cl, 0].astype(np.float32) / 32768.0
for spec in sys.argv[2:]:
    name, ckpt = spec.split("=")
    model, h = infer.load_model(ckpt, f"{C}/third_party/MP-SENet/best_ckpt/config.json", "cuda")
    outs = np.stack([np.asarray(infer.enhance(model, h, noisy[i], "cuda", tta=1), np.float32)[:48000] for i in range(len(noisy))])
    np.save(f"{R}/30_cands/cand_{name}.npy", outs)
    print(name, outs.shape, float(np.abs(outs).max()), flush=True)
