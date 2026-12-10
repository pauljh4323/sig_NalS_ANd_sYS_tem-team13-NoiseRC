
import sys, time, numpy as np
sys.path.insert(0, "/content/ideas")
import tf_run
A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r"); out = np.zeros((400, 48000), np.float32); t0 = time.time()
for i in range(400):
    out[i] = tf_run.run(A[i, 0].astype(np.float64) / 32768, "direct", False)
    if i % 50 == 0: print(i, round(time.time() - t0), flush=True)
np.save("/content/ideas/cand_TF_Locoformer_DNS.npy", out); print("DONE", round(time.time() - t0), flush=True)
