"""P2 outputs on v4-clean 482: (1) save-level variants a/b/c, (2) PCS400 alpha sweep. Odd = select, even = confirm."""
import sys, numpy as np, pandas as pd, torch
from multiprocessing import Pool
from pesq import pesq

R = sys.argv[1]
D = f"{R}/29_p2_v4"
PCS400 = np.ones(201)
PCS400[3:5] = 1.070175439; PCS400[5:8] = 1.182456140; PCS400[8:10] = 1.287719298
PCS400[10:110] = 1.4; PCS400[110:130] = 1.322807018; PCS400[130:160] = 1.238596491
PCS400[160:190] = 1.161403509; PCS400[190:] = 1.077192982
HANN = torch.hann_window(400)
TARGET_RMS = 0.079130


def to_pcm16(y):  # same as the teammate's nrc.io.to_pcm16
    return np.clip(np.round(np.asarray(y, np.float64) * 32768.0), -32768, 32767).astype(np.int16)


def peak(y, p):
    return y * (p / (np.abs(y).max() + 1e-12))


def pcs(y, alpha, level):
    base = peak(y, 0.9) if level == "peak" else y * (TARGET_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-12))
    w = torch.from_numpy(base).float()[None]
    sp = torch.stft(w, 400, 100, 400, HANN, center=True, return_complex=True)
    ex = torch.from_numpy(1 + alpha * (PCS400 - 1)).float()[None, :, None]
    out = torch.istft(torch.polar(torch.expm1(ex * torch.log1p(sp.abs())), torch.angle(sp)),
                      400, 100, 400, HANN, center=True, length=w.shape[1])[0].numpy().astype(np.float64)
    return out


def score(a):
    clean, y = a
    return pesq(16000, clean, to_pcm16(y).astype(np.float64), "wb")


def main():
    arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
    fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
    fl = fl[fl.set == "v4"].reset_index(drop=True)
    cl = fl.idx[fl.clean_for_team].values
    P2 = np.zeros((len(cl), 48000))
    for s in range(4):
        P2[np.load(f"{D}/p2_idx{s}.npy")] = np.load(f"{D}/p2_out{s}.npy")
    clean = arr[cl, 1].astype(np.float64)
    odd = cl % 2 == 1
    V = {"a_asis": P2, "b_peak0.9": np.stack([peak(y, .9) for y in P2]), "c_peak0.5": np.stack([peak(y, .5) for y in P2]),
         "d_peak0.95": np.stack([peak(y, .95) for y in P2])}
    for lv in ("peak", "rms"):
        for a in (0.5, 1.0, 1.5):
            V[f"pcs{a}_{lv}"] = np.stack([peak(pcs(y, a, lv), .9) for y in P2])
    res = {}
    with Pool(6) as p:
        for k, v in V.items():
            res[k] = np.array(p.map(score, [(clean[i], v[i]) for i in range(len(cl))], chunksize=8))
            print(k, round(res[k].mean(), 4), flush=True)
    df = pd.DataFrame(res); df.insert(0, "v4_idx", cl); df["out_rms"] = np.sqrt((P2 ** 2).mean(1)); df.to_csv(f"{D}/p2_perclip.csv", index=False)
    rng = np.random.default_rng(0)

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}] n={len(d)}"

    for k in ("b_peak0.9", "c_peak0.5", "d_peak0.95"):
        d = df[k].values - df["a_asis"].values
        print(f"LEVEL {k}-a all {ci(d)} | odd {ci(d[odd])} | even {ci(d[~odd])}")
    lo = df.out_rms.values <= np.median(df.out_rms.values)
    d = df["b_peak0.9"].values - df["a_asis"].values
    print(f"LEVEL b-a low-rms half {ci(d[lo])} | high-rms half {ci(d[~lo])}")
    for k in [c for c in df.columns if c.startswith("pcs")]:
        d = df[k].values - df["b_peak0.9"].values
        print(f"PCS {k} - b all {ci(d)} | odd {ci(d[odd])} | even {ci(d[~odd])}")


main()
