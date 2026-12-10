
import os, sys, time, pickle, itertools, numpy as np, scipy.signal as ss
sys.path.insert(0, "/content/ideas")
import ideas_lib
while not (os.path.exists("/content/hu/s3/step3000.pt") and os.path.exists("/content/hu/s4/step3000.pt")): time.sleep(20)
time.sleep(10)
base = np.load("/content/ideas/pesq_c2500.npy"); p2s = np.load("/content/ideas/pesq_p2.npy")
O, S = {}, {}
O["c2500"] = np.load("/content/ideas/out_c2500.npy"); S["c2500"] = base
O["c3000"] = np.load("/content/ideas/out_c3000.npy"); S["c3000"] = np.load("/content/ideas/pesq_c3000.npy")
for sd in ("s3", "s4"):
    for st in (1000, 1500, 2000, 2500, 3000):
        k = f"{sd}_{st}"; O[k] = ideas_lib.post_outputs(f"/content/hu/{sd}/step{st:04d}.pt"); S[k] = ideas_lib.score(O[k])
        print(k, round(float(np.nanmean(S[k])), 4), "vs c2500", ideas_lib.ci(S[k] - base), flush=True)
best = {sd: max((k for k in S if k.startswith(sd)), key=lambda k: np.nanmean(S[k])) for sd in ("s3", "s4")}
print("best per seed by v5hu:", best, flush=True)
def stft(y): return ss.stft(y, nperseg=512, noverlap=384, window="hann", boundary="zeros", padded=True)[2]
def istft(Z, n): return ss.istft(Z, nperseg=512, noverlap=384, window="hann", boundary=True)[1][:n]
def fuse(p, c, w):
    Pz, Cz = stft(p), stft(c); a = (np.abs(Cz) * np.abs(Pz)).sum() / max((np.abs(Cz) ** 2).sum(), 1e-12)
    return istft(((1 - w) * np.abs(Pz) + w * a * np.abs(Cz)) * np.exp(1j * np.angle(Pz)), len(p))
TF = np.load("/content/ideas/cand_TF_Locoformer_DNS.npy").astype(np.float64)
combos = {"3 seeds, best step each (c2500 + best_s3 + best_s4)": ["c2500", best["s3"], best["s4"]],
          "3 seeds, step 3000 each (no selection)": ["c3000", "s3_3000", "s4_3000"],
          "2 seeds (c2500 + best_s3)": ["c2500", best["s3"]],
          "3 seeds x 2 steps (2500+3000)": ["c2500", "c3000", "s3_2500", "s3_3000", "s4_2500", "s4_3000"]}
res = {}
for nm, ks in combos.items():
    ens = np.stack([np.mean([O[k][i].astype(np.float64) for k in ks], 0) for i in range(400)]); s = ideas_lib.score(ens); res[nm] = s
    ref = np.mean([np.nanmean(S[k]) for k in ks])
    print(nm, round(float(np.nanmean(s)), 4), "vs c2500", ideas_lib.ci(s - base), "| mean of members", round(float(ref), 4), flush=True)
    f = np.stack([fuse(ens[i], TF[i], 0.04) for i in range(400)]); sf = ideas_lib.score(f); res[nm + " + TF w0.04"] = sf
    print("   + TF-Locoformer mag fusion w=0.04:", round(float(np.nanmean(sf)), 4), "vs c2500", ideas_lib.ci(sf - base), "vs ensemble", ideas_lib.ci(sf - s), flush=True)
pickle.dump({"S": S, "res": res, "best": best}, open("/content/ideas/seeds_res.pkl", "wb")); print("SEEDS EVAL DONE", flush=True)
