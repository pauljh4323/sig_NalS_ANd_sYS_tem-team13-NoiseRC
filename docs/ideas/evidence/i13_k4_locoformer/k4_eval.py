
import sys, os, pickle, numpy as np, scipy.signal as ss
sys.path.insert(0, "/content/ideas"); sys.path.insert(0, "/content/team_p2")
import ideas_lib as L3, ideas_lib4 as L4
V5A, V4A = "/content/v5/v5hu_int16.npy", "/content/v5/v4even_int16.npy"
# ---- candidate files with TF as 4th channel
c3 = np.load("/content/v5/v5hu_cands_cpu.npy"); tf5 = np.load("/content/ideas/cand_TF_Locoformer_DNS.npy").astype(np.float32)
np.save("/content/v5/v5hu_cands4.npy", np.concatenate([c3, tf5[:, None]], 1)); print("v5hu cands4", c3.shape, tf5.shape, flush=True)
n4 = len(np.load(V4A, mmap_mode="r")); parts = {}
for k in (0, 1):
    idx = np.load(f"/content/v4c/cand_idx{k}.npy"); tidx = np.load(f"/content/v4c/tf_idx{k}.npy"); assert (idx == tidx).all()
    z, m, q = (np.load(f"/content/v4c/cand_{c}{k}.npy") for c in "zmq"); t = np.load(f"/content/v4c/tf_out{k}.npy")
    for j, i in enumerate(idx): parts[int(i)] = np.stack([z[j], m[j], q[j], t[j]])
assert sorted(parts) == list(range(n4)), (len(parts), n4)
np.save("/content/v5/v4even_cands4.npy", np.stack([parts[i] for i in range(n4)]).astype(np.float32)); print("v4even cands4 ok", n4, flush=True)
C5, C4 = "/content/v5/v5hu_cands4.npy", "/content/v5/v4even_cands4.npy"
for p, src in ((C5, "v5hu"), (C4, "v4even")):  # 3-candidate view for K=3 checkpoints
    a = np.load(p); np.save(p.replace("cands4", "cands3"), a[:, :3])
C5_3, C4_3 = C5.replace("cands4", "cands3"), C4.replace("cands4", "cands3")
BASE = "/content/ideas/pesq_c2500.npy"
res = {}; base5 = np.load(BASE)
def run4(ck, arr, cand, tag):
    o = L4.post_outputs(ck, arr, cand, workers=8); s = L3.score(o, arr, workers=8); res[tag] = (s, o); return s
# ---- K=4 checkpoints on v5hu
for sd in ("k4s2", "k4s3"):
    for st in (0, 500, 1000, 1500, 2000, 2500, 3000):
        tag = f"{sd}_{st}"; s = run4(f"/content/hu/{sd}/step{st:04d}.pt", V5A, C5, tag)
        print(tag, round(float(np.nanmean(s)), 4), "vs CTRL2500", L3.ci(s - base5), flush=True)
pickle.dump({k: v[0] for k, v in res.items()}, open("/content/ideas/k4_v5hu_scores.pkl", "wb"))
print("V5HU K4 EVAL DONE", flush=True)
