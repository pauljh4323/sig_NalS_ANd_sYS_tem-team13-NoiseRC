"""Score z11a, P2 and level-fixed P2 on v5hu (CPU outputs from run_p2_set.py).
Level fix = peak-normalise to 0.9 before the int16 save (I01). z11a is reported as saved (rms_norm level) and peak-0.9.
usage: python analyze_v5hu.py <v5 dir> [workers]  -> v5hu_perclip.csv, v5hu_tables.md (stdout)"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pesq import pesq

D = Path(sys.argv[1])
W = int(sys.argv[2]) if len(sys.argv) > 2 else 6
O = Path(sys.argv[3]) if len(sys.argv) > 3 else D  # directory with the shard outputs (CPU run: D, GPU run: D/gpu)
HIDDEN_Z11A = 3.291


def pcm(y, peak=None):
    y = np.asarray(y, np.float64)
    if peak is not None:
        y = y * (peak / (np.abs(y).max() + 1e-12))
    return np.clip(np.round(y * 32768), -32768, 32767)


def sc(a):
    ref, deg = a
    try:
        return pesq(16000, ref, deg, "wb")
    except Exception:  # noqa: BLE001  (degenerate clip)
        return np.nan


def load(prefix, n):
    out = np.zeros((n, 48000), np.float32)
    for s in range(6):
        out[np.load(O / f"p2_idx{s}.npy")] = np.load(O / f"{prefix}{s}.npy")
    return out


arr = np.load(D / "v5hu_int16.npy")
meta = pd.read_csv(D / "v5hu_samples.csv")
n = len(arr)
P2, Z = load("p2_out", n), load("z11a_out", n)
ref = arr[:, 1].astype(np.float64)
jobs = {
    "noisy": [arr[i, 0].astype(np.float64) for i in range(n)],
    "z11a_asis": [pcm(Z[i]) for i in range(n)],
    "z11a_fix": [pcm(Z[i], 0.9) for i in range(n)],
    "p2_asis": [pcm(P2[i]) for i in range(n)],
    "p2_fix": [pcm(P2[i], 0.9) for i in range(n)],
}
res = {}
with Pool(W) as p:
    for k, v in jobs.items():
        res[k] = np.array(p.map(sc, [(ref[i], v[i]) for i in range(n)]))
        print(k, "mean", np.nanmean(res[k]).round(4), flush=True)
d = pd.concat([meta, pd.DataFrame(res)], axis=1)
d["category"] = d.noise_group.str.split(":").str[0]
d.to_csv(O / "v5hu_perclip.csv", index=False)

rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return f"{x.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"


print("\n### 전체 (v5hu 400개, 챌린지 SNR 분포)\n")
print("| 출력 | 평균 PESQ | 95% CI(평균) |\n|---|---|---|")
for k in res:
    x = d[k].dropna().values
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    print(f"| {k} | {x.mean():.4f} | [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}] |")
print("\n### 짝지은 차이 (95% CI)\n")
print("| 비교 | 전체 400 | 홀수 200 | 짝수 200 |\n|---|---|---|---|")
odd, even = d.idx % 2 == 1, d.idx % 2 == 0
for a, b, name in (("p2_fix", "p2_asis", "P2 레벨 수정 − P2 그대로"), ("p2_fix", "z11a_fix", "P2 레벨 수정 − z11a(피크 0.9)"),
                   ("p2_asis", "z11a_asis", "P2 그대로 − z11a 그대로"), ("z11a_fix", "z11a_asis", "z11a 피크 0.9 − z11a 그대로")):
    df = d[a] - d[b]
    print(f"| {name} | {ci(df)} | {ci(df[odd])} | {ci(df[even])} |")
print("\n### SNR별 평균\n")
print("| SNR | 파일 | noisy | z11a(그대로) | z11a(피크 0.9) | P2 그대로 | P2 레벨 수정 | P2 − z11a(피크 0.9) |\n|---|---|---|---|---|---|---|---|")
for s, g in d.groupby("snr_db"):
    print(f"| {s} | {len(g)} | {g.noisy.mean():.3f} | {g.z11a_asis.mean():.3f} | {g.z11a_fix.mean():.3f} | {g.p2_asis.mean():.3f} | {g.p2_fix.mean():.3f} | {(g.p2_fix - g.z11a_fix).mean():+.3f} |")
print("\n### 잡음 그룹별 평균\n")
print("| 잡음 그룹 | 파일 | z11a(피크 0.9) | P2 레벨 수정 | P2 − z11a [95% CI] |\n|---|---|---|---|---|")
for gname, g in d.groupby("noise_group"):
    print(f"| {gname} | {len(g)} | {g.z11a_fix.mean():.3f} | {g.p2_fix.mean():.3f} | {ci(g.p2_fix - g.z11a_fix)} |")
print("\n### 히든 비교\n")
zf, za = d.z11a_fix.mean(), d.z11a_asis.mean()
print(f"- z11a 히든(리더보드) {HIDDEN_Z11A}. v5hu에서 z11a: 그대로 {za:.4f}, 피크 0.9 {zf:.4f} → 히든과의 차이 {za - HIDDEN_Z11A:+.3f} / {zf - HIDDEN_Z11A:+.3f}.")
print("- 비교 기준: v4 600 단순 평균 3.1314(−0.160), v4를 챌린지 SNR로 재가중 3.5685(+0.278), 같은 방식 B 3.5915(+0.300).")
