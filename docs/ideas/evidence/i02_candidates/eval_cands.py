"""P2' candidate preview on v4-clean 482: magnitude-only weighted fusion of each candidate into the level-fixed P2 output."""
import os, sys, numpy as np, pandas as pd, torch
from multiprocessing import Pool
from pesq import pesq

R = sys.argv[1]
D = f"{R}/30_cands"
HANN = torch.hann_window(512)
WS = (0.05, 0.10, 0.20)


def peak(y, p=0.9):
    return y * (p / (np.abs(y).max() + 1e-12))


def pcm(y):
    return np.clip(np.round(y * 32768.0), -32768, 32767)


def fuse(p, c, w):
    c = c * (np.sqrt(np.mean(p ** 2)) / (np.sqrt(np.mean(c ** 2)) + 1e-12))
    P = torch.stft(torch.from_numpy(p).float(), 512, 128, 512, HANN, return_complex=True)
    Cc = torch.stft(torch.from_numpy(c).float(), 512, 128, 512, HANN, return_complex=True)
    mag = P.abs() ** (1 - w) * Cc.abs() ** w
    return torch.istft(torch.polar(mag, torch.angle(P)), 512, 128, 512, HANN, length=len(p)).numpy().astype(np.float64)


def score(a):
    clean, y = a
    try:
        return pesq(16000, clean, pcm(peak(y)), "wb")
    except Exception:  # noqa: BLE001
        return float("nan")


def shards(prefix, folder, n=482):
    out = np.zeros((n, 48000))
    for s in range(4):
        out[np.load(f"{folder}/{prefix}_idx{s}.npy")] = np.load(f"{folder}/{prefix}_out{s}.npy")
    return out


def main():
    arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
    fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
    cl = fl[fl.set == "v4"].reset_index(drop=True).pipe(lambda d: d.idx[d.clean_for_team].values)
    clean = arr[cl, 1].astype(np.float64)
    odd = cl % 2 == 1
    P2 = shards("p2", f"{R}/29_p2_v4")
    zip_all = np.zeros((len(arr), 48000), np.int16)
    for s in range(4):
        zip_all[s::4] = np.load(f"{R}/28_zip_v4/zip_out{s}.npy")
    cands = {"dns": np.load(f"{R}/27_dns_fusion/Edns_v4.npy").astype(np.float64),
             "z11a": np.load(f"{R}/28_zip_v4/out_z11a_482.npy")[cl].astype(np.float64) / 32768,
             "zipS": zip_all[cl].astype(np.float64) / 32768}
    if os.path.exists(f"{D}/zipbase_out3.npy"):
        cands["zipbase"] = shards("zipbase", D)
    for name in ("ft03", "ft05", "train01"):
        if os.path.exists(f"{D}/cand_{name}.npy"):
            cands[name] = np.load(f"{D}/cand_{name}.npy").astype(np.float64)
    res = {}
    with Pool(6) as pool:
        def run(key, ys):
            res[key] = np.array(pool.map(score, [(clean[i], ys[i]) for i in range(len(cl))], chunksize=8))
            print(key, round(float(np.nanmean(res[key])), 4), flush=True)
        run("P2", P2)
        for name, c in cands.items():
            run(f"solo_{name}", c)
        for name, c in cands.items():
            if name == "z11a":
                continue  # z11a is already inside P2; kept only as a standalone reference
            for w in WS:
                run(f"fus_{name}_{w}", np.stack([fuse(P2[i], c[i], w) for i in range(len(cl))]))
    df = pd.DataFrame(res); df.insert(0, "v4_idx", cl); df.to_csv(f"{D}/cands_perclip.csv", index=False)
    ok = ~df.isna().any(axis=1).values
    print("NaN rows dropped", int((~ok).sum()), flush=True)
    df, odd = df[ok].reset_index(drop=True), odd[ok]
    rng = np.random.default_rng(0)

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]"

    print("P2 mean", round(df.P2.mean(), 4), "odd", round(df.P2[odd].mean(), 4), "even", round(df.P2[~odd].mean(), 4))
    for name in cands:
        solo = df[f"solo_{name}"].values
        line = f"CAND {name}: solo {solo.mean():.4f}  corr(solo,P2) {np.corrcoef(solo, df.P2)[0, 1]:.3f}  oracle(max(P2,solo)) {np.maximum(solo, df.P2).mean():.4f} (+{np.maximum(solo, df.P2).mean() - df.P2.mean():.4f})"
        print(line)
        if name == "z11a":
            continue
        best_w = max(WS, key=lambda w: (df[f"fus_{name}_{w}"].values - df.P2.values)[odd].mean())
        for w in WS:
            d = df[f"fus_{name}_{w}"].values - df.P2.values
            tag = "  <- chosen on odd" if w == best_w else ""
            print(f"   w={w}: odd {ci(d[odd])} | even {ci(d[~odd])} | all {ci(d)}{tag}")


main()
