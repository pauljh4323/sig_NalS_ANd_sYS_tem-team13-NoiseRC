
import time, numpy as np, onnxruntime, dpdfnet
A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r"); out = np.zeros((400, 48000), np.float32); t0 = time.time()
for i in range(400):
    y = np.asarray(dpdfnet.enhance(A[i, 0].astype(np.float32) / 32768, 16000, model="dpdfnet8")).reshape(-1)
    y = y[:48000] if len(y) >= 48000 else np.pad(y, (0, 48000 - len(y)))
    out[i] = y
    if i % 50 == 0: print(i, round(time.time() - t0), flush=True)
np.save("/content/ideas/cand_DPDFNet8.npy", out); print("DONE", round(time.time() - t0), flush=True)
