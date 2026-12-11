"""Score K=4 post-filter checkpoints on v5hu (400) from the CPU candidate cache (CPU post-filter -> peak 0.9 -> int16 -> pesq wb).
Selection split: fixed random halves S1 (select) / S2 (report) of v5hu, seed 20261211. Baseline = K=4 seed 2 step 2500 per-clip scores.
usage: python eval_k4x.py <tag> <ckpt> [<ckpt> ...]   (appends rows to /content/k4n/k4x_scores.csv, per-clip scores to /content/k4n/pc_<tag>_<step>.npy)
env ARR, CAND (default v5hu / v5hu_cands4), WORKERS"""
import os, pickle, sys, time
import numpy as np
sys.path.insert(0, "/content/ideas"); sys.path.insert(0, "/content/team_p2")
import ideas_lib as L3, ideas_lib4 as L4
ARR = os.environ.get("ARR", "/content/v5/v5hu_int16.npy"); CAND = os.environ.get("CAND", "/content/v5/v5hu_cands4.npy")
W = int(os.environ.get("WORKERS", 11)); SET = os.environ.get("SET", "v5hu")
if not os.path.exists(CAND) and SET == "v5hu":
    c3 = np.load("/content/v5/v5hu_cands_cpu.npy"); tf5 = np.load("/content/ideas/cand_TF_Locoformer_DNS.npy").astype(np.float32)
    np.save(CAND, np.concatenate([c3, tf5[:, None]], 1))
BASE = pickle.load(open("/content/k4n/base_k4_v5hu.pkl", "rb"))["k4s2_2500"] if SET == "v5hu" else None
perm = np.random.default_rng(20261211).permutation(400); S1, S2 = np.sort(perm[:200]), np.sort(perm[200:])
tag, cks = sys.argv[1], sys.argv[2:]
for ck in cks:
    t0 = time.time(); step = os.path.basename(ck).replace("step", "").replace(".pt", "")
    o = L4.post_outputs(ck, ARR, CAND, workers=W); s = L3.score(o, ARR, workers=W)
    np.save(f"/content/k4n/pc_{tag}_{SET}_{step}.npy", s)
    row = f"{tag},{SET},{step},{np.nanmean(s):.4f},{np.nanmean(s[S1]) if len(s)==400 else np.nan:.4f},{np.nanmean(s[S2]) if len(s)==400 else np.nan:.4f}"
    if BASE is not None:
        d = s - BASE; row += f",{L3.ci(d)},{L3.ci(d[S1])},{L3.ci(d[S2])}"
    row += f",{round(time.time()-t0)}s"
    print(row, flush=True); open("/content/k4n/k4x_scores.csv", "a").write(row + "\n")
