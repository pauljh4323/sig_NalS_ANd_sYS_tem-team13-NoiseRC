
import sys, time, numpy as np, torch
sys.path.insert(0, "/content/ideas")
import tf_run
mix = np.load("/content/hu/mix/mix_ctrl.npy", mmap_mode="r"); n = len(mix)
out = np.zeros((n, 48000), np.float32); t0 = time.time(); B = 8
for s in range(0, n, B):
    x = torch.from_numpy(np.asarray(mix[s:s + B, 0], np.float32) / 32768).to(tf_run.dev)
    with torch.no_grad():
        X = torch.stft(x, 256, 128, window=tf_run.win, return_complex=True)
        Y = tf_run.m(X.transpose(1, 2))[:, 0].transpose(1, 2)
        y = torch.istft(Y, 256, 128, window=tf_run.win, length=x.shape[-1])
    out[s:s + len(x)] = y.float().cpu().numpy()
    if (s // B) % 50 == 0: print(s, n, round(time.time() - t0), flush=True)
np.save("/content/hu/cand/tf_ctrl.npy", out); print("DONE", round(time.time() - t0), flush=True)
