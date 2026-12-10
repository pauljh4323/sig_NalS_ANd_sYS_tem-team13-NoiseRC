
import sys, time, numpy as np
sys.argv = ["x", "/content/team_p2", "/tmp", "/tmp"]
sys.path.insert(0, "/content/ideas")
import gen_cands_gpu as G
A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r")
n = len(A); pos = np.zeros((n, 3, 48000), np.float32); neg = np.zeros((n, 3, 48000), np.float32)
G.cands(A[0, 0].astype(np.float64) / 32768)
t0 = time.time()
for i in range(n):
    x = A[i, 0].astype(np.float64) / 32768
    pos[i] = G.cands(x)
    neg[i] = -G.cands(-x)          # -f(-x)
    if i % 50 == 0: print(i, round(time.time() - t0), flush=True)
np.save("/content/ideas/sf_pos_gpu.npy", pos); np.save("/content/ideas/sf_neg_gpu.npy", neg)
c = np.load("/content/v5/v5hu_cands_cpu.npy", mmap_mode="r")
print("GPU-vs-CPU candidate max abs diff per net:", [float(np.abs(pos[:, k] - c[:, k]).max()) for k in range(3)])
print("DONE", round(time.time() - t0), flush=True)
