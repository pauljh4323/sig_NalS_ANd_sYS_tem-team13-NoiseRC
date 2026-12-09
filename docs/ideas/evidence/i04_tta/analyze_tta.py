"""Circular-shift TTA on the full P2 pipeline, v4-clean 482 (odd = select, even = confirm). Baseline = level-fixed (peak 0.9) P2, shift 0."""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
from pesq import pesq

R = sys.argv[1]
D = f"{R}/31_err_tta"


def peak(y, p=0.9):
    return y * (p / (np.abs(y).max() + 1e-12))


def score(a):
    clean, y = a
    try:
        return pesq(16000, clean, np.clip(np.round(peak(y) * 32768.0), -32768, 32767), "wb")
    except Exception:  # noqa: BLE001
        return float("nan")


def main():
    arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
    fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
    fl = fl[fl.set == "v4"].reset_index(drop=True)
    cl = fl.idx[fl.clean_for_team].values
    pos = {int(v): j for j, v in enumerate(cl)}
    clean = arr[cl, 1].astype(np.float64)
    odd = cl % 2 == 1
    S = {0: np.zeros((len(cl), 48000))}
    for s in range(4):
        S[0][np.load(f"{R}/29_p2_v4/p2_idx{s}.npy")] = np.load(f"{R}/29_p2_v4/p2_out{s}.npy")
    for sh in (25, 50, 75):
        S[sh] = np.zeros((len(cl), 48000))
        for s in range(6):
            ids = np.load(f"{D}/p2_clean_s{sh}_idx{s}.npy")
            S[sh][[pos[int(v)] for v in ids]] = np.load(f"{D}/p2_clean_s{sh}_out{s}.npy")
    V = {f"shift{sh}": S[sh] for sh in S}
    V["TTA2_0_50"] = (S[0] + S[50]) / 2
    V["TTA4_0_25_50_75"] = (S[0] + S[25] + S[50] + S[75]) / 4
    res = {}
    with Pool(10) as pool:
        for k, v in V.items():
            res[k] = np.array(pool.map(score, [(clean[i], v[i]) for i in range(len(cl))], chunksize=8))
            print(k, round(float(np.nanmean(res[k])), 4), flush=True)
    df = pd.DataFrame(res); df.insert(0, "v4_idx", cl); df.to_csv(f"{D}/tta_perclip.csv", index=False)
    ok = ~df.isna().any(axis=1).values
    df, odd = df[ok].reset_index(drop=True), odd[ok]
    rng = np.random.default_rng(0)

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]"

    print("valid", int(ok.sum()), "baseline shift0 mean", round(df.shift0.mean(), 4), "odd", round(df.shift0[odd].mean(), 4), "even", round(df.shift0[~odd].mean(), 4))
    for k in [c for c in df.columns if c not in ("v4_idx", "shift0")]:
        d = df[k].values - df.shift0.values
        print(f"{k} - shift0: odd {ci(d[odd])} | even {ci(d[~odd])} | all {ci(d)}")


main()
