
import sys, pickle, numpy as np, pandas as pd, scipy.signal as ss
sys.path.insert(0, "/content/ideas")
import ideas_lib
P = np.load("/content/ideas/out_c2500.npy").astype(np.float64); base = np.load("/content/ideas/pesq_c2500.npy")
C = np.load("/content/ideas/cand_TF_Locoformer_DNS.npy").astype(np.float64)
meta = pd.read_csv("/content/v5/v5hu_perclip.csv"); cat = meta.noise_group.str.split(":").str[0].values
def stft(y): return ss.stft(y, nperseg=512, noverlap=384, window="hann", boundary="zeros", padded=True)[2]
def istft(Z, n): return ss.istft(Z, nperseg=512, noverlap=384, window="hann", boundary=True)[1][:n]
def fuse(p, c, w, mode):
    Pz, Cz = stft(p), stft(c); a = (np.abs(Cz) * np.abs(Pz)).sum() / max((np.abs(Cz) ** 2).sum(), 1e-12)
    if mode == "mag": return istft(((1 - w) * np.abs(Pz) + w * a * np.abs(Cz)) * np.exp(1j * np.angle(Pz)), len(p))
    return istft((1 - w) * Pz + w * a * Cz, len(p))
res = {}
for mode in ("mag", "complex"):
    for w in (0.02, 0.03, 0.05, 0.07, 0.1):
        out = np.stack([fuse(P[i], C[i], w, mode) for i in range(400)]); s = ideas_lib.score(out); res[(mode, w)] = s
        print(mode, w, round(float(np.nanmean(s)), 4), "vs c2500", ideas_lib.ci(s - base), flush=True)
s = res[("mag", 0.05)]
print("by category (mag w=0.05):", {k: round(float((s - base)[cat == k].mean()), 4) for k in sorted(set(cat))})
print("by SNR:", {k: round(float((s - base)[meta.snr_db.values == k].mean()), 4) for k in (0, 5, 10, 15)})
print("odd/even:", ideas_lib.ci((s - base)[np.arange(400) % 2 == 1]), ideas_lib.ci((s - base)[np.arange(400) % 2 == 0]))
pickle.dump(res, open("/content/ideas/tf_grid.pkl", "wb")); print("GRID DONE", flush=True)
