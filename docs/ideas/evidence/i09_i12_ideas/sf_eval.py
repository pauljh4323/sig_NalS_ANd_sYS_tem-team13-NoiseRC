
import os, sys, time, itertools, pickle, numpy as np
sys.path.insert(0, "/content/ideas")
import ideas_lib
while not os.path.exists("/content/ideas/sf_neg_gpu.npy"): time.sleep(20)
time.sleep(15)
pos = np.load("/content/ideas/sf_pos_gpu.npy"); neg = np.load("/content/ideas/sf_neg_gpu.npy")
ck = "/content/ideas/ckpt_ctrl/step2500.pt"; res = {}
base = np.load("/content/ideas/pesq_c2500.npy")
for r in range(0, 4):
    for sub in itertools.combinations(range(3), r):
        name = "".join("zmq"[k] for k in sub) or "none_gpu_control"
        c = pos.copy()
        for k in sub: c[:, k] = 0.5 * (pos[:, k] + neg[:, k])
        p = f"/content/ideas/sf_c_{name}.npy"; np.save(p, c)
        t0 = time.time(); out = ideas_lib.post_outputs(ck, cand=p, workers=4); s = ideas_lib.score(out, workers=4); res[name] = s
        os.remove(p)
        print(name, round(float(np.nanmean(s)), 4), "vs cached-CPU c2500", ideas_lib.ci(s - base), round(time.time() - t0), flush=True)
        pickle.dump(res, open("/content/ideas/sf_res.pkl", "wb"))
print("DONE")
