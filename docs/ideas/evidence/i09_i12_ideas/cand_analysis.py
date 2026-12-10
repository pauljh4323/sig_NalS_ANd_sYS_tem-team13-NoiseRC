
import os, sys, pickle, numpy as np, pandas as pd, scipy.signal as ss
sys.path.insert(0, "/content/ideas")
import ideas_lib
names = sys.argv[1:]
P = np.load("/content/ideas/out_c2500.npy").astype(np.float64); base = np.load("/content/ideas/pesq_c2500.npy")
noisy_p = pd.read_csv("/content/v5/v5hu_perclip.csv").noisy.values
def stft(y): return ss.stft(y, nperseg=512, noverlap=384, window="hann", boundary="zeros", padded=True)[2]
def istft(Z, n): return ss.istft(Z, nperseg=512, noverlap=384, window="hann", boundary=True)[1][:n]
def fuse(p, c, w):
    Pz, Cz = stft(p), stft(c); a = (np.abs(Cz) * np.abs(Pz)).sum() / max((np.abs(Cz) ** 2).sum(), 1e-12)
    M = (1 - w) * np.abs(Pz) + w * a * np.abs(Cz)
    return istft(M * np.exp(1j * np.angle(Pz)), len(p))
rows = []; res = {}
for nm in names:
    C = np.load(f"/content/ideas/cand_{nm}.npy").astype(np.float64)
    s = ideas_lib.score(C, workers=5); res[(nm, "alone")] = s
    orc = np.maximum(base, s)
    row = dict(cand=nm, alone=np.nanmean(s), noisy=noisy_p.mean(), P2ctrl=np.nanmean(base), oracle=np.nanmean(orc), oracle_gain=ideas_lib.ci(orc - base),
               corr_pesq=float(np.corrcoef(s, base)[0, 1]), corr_gain_over_noisy=float(np.corrcoef(s - noisy_p, base - noisy_p)[0, 1]),
               frac_cand_better=float(np.mean(s > base)))
    for w in (0.05, 0.1, 0.2):
        out = np.stack([fuse(P[i], C[i], w) for i in range(400)]); sw = ideas_lib.score(out, workers=5); res[(nm, w)] = sw
        row[f"fuse_w{w}"] = ideas_lib.ci(sw - base)
    rows.append(row); print(row, flush=True)
    pickle.dump(res, open("/content/ideas/cand_res.pkl", "wb")); pd.DataFrame(rows).to_csv("/content/ideas/cand_summary.csv", index=False)
print("DONE")
