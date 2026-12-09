"""Zip vs z11a vs DNS paired comparison + PCS(alpha) sweep on v4-clean 482 (odd/even split by v4 index)."""
import sys, numpy as np, pandas as pd, torch, scipy.signal as ss
from multiprocessing import Pool
from pesq import pesq

R = sys.argv[1]
D = f"{R}/28_zip_v4"
PCS400 = np.ones(201)
PCS400[3:5] = 1.070175439; PCS400[5:8] = 1.182456140; PCS400[8:10] = 1.287719298
PCS400[10:110] = 1.4; PCS400[110:130] = 1.322807018; PCS400[130:160] = 1.238596491
PCS400[160:190] = 1.161403509; PCS400[190:] = 1.077192982
TARGET_RMS = 0.079130
HAM = torch.from_numpy(ss.windows.hamming(400)).float()
HANN = torch.hann_window(512)


def boost(y):
    return np.clip(y / (np.abs(y).max() + 1e-12) * 0.95, -1, 1)


def to_rms(y):
    return y * (TARGET_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-12))


def pcs(y, alpha):
    """PCS400 (Chiang et al.) on log1p magnitude, exponent 1+alpha*(table-1); phase untouched."""
    if alpha == 0:
        return y
    w = torch.from_numpy(to_rms(y)).float()[None]
    sp = torch.stft(w, 400, 100, 400, HAM, center=True, return_complex=True)
    ex = torch.from_numpy(1 + alpha * (PCS400 - 1)).float()[None, :, None]
    mag = torch.expm1(ex * torch.log1p(sp.abs()))
    out = torch.istft(torch.polar(mag, torch.angle(sp)), 400, 100, 400, HAM, center=True, length=w.shape[1])
    return out[0].numpy()


def fuse(e, t, w=0.10):
    t = t * (np.sqrt(np.mean(e ** 2)) / (np.sqrt(np.mean(t ** 2)) + 1e-12))
    E = torch.stft(torch.from_numpy(e).float(), 512, 256, 512, HANN, return_complex=True)
    T = torch.stft(torch.from_numpy(t).float(), 512, 256, 512, HANN, return_complex=True)
    mag = E.abs() ** w * T.abs() ** (1 - w)
    ph = torch.angle(w * E + (1 - w) * T)
    return torch.istft(torch.polar(mag, ph), 512, 256, 512, HANN, length=len(e)).numpy()


def score(args):
    clean, y = args
    y16 = np.round(boost(y) * 32767).astype(np.float64)
    try:
        return pesq(16000, clean, y16, "wb")
    except Exception:  # noqa: BLE001  # PESQ can fail on a silent / degenerate clip; recorded as NaN and dropped pairwise
        return float("nan")


def main():
    arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
    flags = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
    flags = flags[flags.set == "v4"].reset_index(drop=True)
    cl_idx = flags.idx[flags.clean_for_team].values
    assert len(cl_idx) == 482, len(cl_idx)
    zip_all = np.zeros((len(arr), 48000), np.int16)
    for s in range(4):
        zip_all[s::4] = np.load(f"{D}/zip_out{s}.npy")
    Z = zip_all[cl_idx].astype(np.float64) / 32768
    T = np.load(f"{D}/out_z11a_482.npy")[cl_idx].astype(np.float64) / 32768  # file holds all 600 v4 rows (zeros outside the 482)
    E = np.load(f"{R}/27_dns_fusion/Edns_v4.npy").astype(np.float64)
    clean = arr[cl_idx, 1].astype(np.float64)
    variants = {"zip": Z, "z11a": T, "dns": E}
    variants["fus_z11a_dns"] = np.stack([fuse(E[i], T[i]) for i in range(482)])
    for a in (0.5, 1.0, 1.5):
        variants[f"pcs{a}_z11a"] = np.stack([pcs(T[i], a) for i in range(482)])
        variants[f"pcs{a}_fus"] = np.stack([pcs(variants["fus_z11a_dns"][i], a) for i in range(482)])
    res = {}
    with Pool(6) as p:
        for k, v in variants.items():
            res[k] = np.array(p.map(score, [(clean[i], v[i]) for i in range(482)], chunksize=8))
            print(k, round(res[k].mean(), 4), flush=True)
    df = pd.DataFrame(res); df.insert(0, "v4_idx", cl_idx); df.to_csv(f"{D}/perclip.csv", index=False)
    print("NaN counts", df.isna().sum().to_dict(), flush=True)
    ok = ~df.isna().any(axis=1).values
    df, cl_idx = df[ok].reset_index(drop=True), cl_idx[ok]
    print("valid clips", ok.sum(), "means", df.drop(columns="v4_idx").mean().round(4).to_dict(), flush=True)
    odd = cl_idx % 2 == 1
    rng = np.random.default_rng(0)

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]"

    for a, b in (("zip", "z11a"), ("zip", "dns"), ("fus_z11a_dns", "z11a")):
        d = df[a].values - df[b].values
        print(f"PAIR {a}-{b} all {ci(d)} | odd {ci(d[odd])} | even {ci(d[~odd])}")
    for base in ("z11a", "fus_z11a_dns"):
        for a in (0.5, 1.0, 1.5):
            k = f"pcs{a}_" + ("z11a" if base == "z11a" else "fus")
            d = df[k].values - df[base].values
            print(f"PCS a={a} on {base} all {ci(d)} | odd {ci(d[odd])} | even {ci(d[~odd])}")


main()
