
import sys, pickle, numpy as np, scipy.signal as ss
sys.path.insert(0, "/content/ideas"); sys.path.insert(0, "/content/team_p2")
import ideas_lib as L3, ideas_lib4 as L4
V4A, C4, C4_3 = "/content/v5/v4even_int16.npy", "/content/v5/v4even_cands4.npy", "/content/v5/v4even_cands3.npy"
D = "/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude/colab/results/35_hu_retrain/ckpt_ctrl"
res, outs = {}, {}
def run(ck, cand, tag):
    o = L4.post_outputs(ck, V4A, cand, workers=8); s = L3.score(o, V4A, workers=8); res[tag] = s; outs[tag] = o
    print(tag, round(float(np.nanmean(s)), 4), flush=True)
run("/content/team_p2/weights/post_p2.pt", C4_3, "p2_fix")
run(f"{D}/step2500.pt", C4_3, "ctrl2500"); run(f"{D}/step3000.pt", C4_3, "ctrl3000")
def stft(y): return ss.stft(y, nperseg=512, noverlap=384, window="hann", boundary="zeros", padded=True)[2]
def istft(Z, n): return ss.istft(Z, nperseg=512, noverlap=384, window="hann", boundary=True)[1][:n]
def fuse(p, c, w):
    Pz, Cz = stft(p), stft(c); a = (np.abs(Cz) * np.abs(Pz)).sum() / max((np.abs(Cz) ** 2).sum(), 1e-12)
    return istft(((1 - w) * np.abs(Pz) + w * a * np.abs(Cz)) * np.exp(1j * np.angle(Pz)), len(p))
TF = np.load(C4, mmap_mode="r")[:, 3].astype(np.float64)
for w in (0.03, 0.05):
    f = np.stack([fuse(outs["ctrl2500"][i].astype(np.float64), TF[i], w) for i in range(len(TF))]); res[f"ctrl2500_fuse{w}"] = L3.score(f, V4A, workers=8)
    print("ctrl2500 + TF fuse", w, round(float(np.nanmean(res[f"ctrl2500_fuse{w}"])), 4), flush=True)
for sd in ("k4s2", "k4s3"):
    for st in (500, 1000, 1500, 2000, 2500, 3000): run(f"/content/hu/{sd}/step{st:04d}.pt", C4, f"{sd}_{st}")
b = res["p2_fix"]; c = res["ctrl2500"]; f = res["ctrl2500_fuse0.05"]
for k, v in res.items():
    if k.startswith("k4"): print(k, "vs P2fix", L3.ci(v - b), "| vs CTRL2500", L3.ci(v - c), "| vs CTRL+fuse0.05", L3.ci(v - f), flush=True)
pickle.dump(res, open("/content/ideas/k4_v4_scores.pkl", "wb")); print("V4 K4 EVAL DONE", flush=True)
