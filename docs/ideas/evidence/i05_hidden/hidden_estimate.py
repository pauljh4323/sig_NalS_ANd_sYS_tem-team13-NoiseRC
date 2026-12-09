"""Reweight v4 per-file PESQ to the challenge SNR distribution and estimate a hidden-set score.

Inputs : 31_err_tta/err_perclip.csv (v4 600: p2 = level-fixed P2, z11a), 29_p2_v4/p2_perclip.csv (482: a_asis, b_peak0.9)
         train/validation samples.csv (challenge SNR counts)
Output : markdown on stdout, hidden_estimate.json
usage  : python hidden_estimate.py <for_claude dir>
"""
import json
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
HIDDEN_Z11A = 3.291  # z11a leaderboard score (hidden 483 files), given by the user
BINS = [0, 5, 10, 15]
rng = np.random.default_rng(0)

tr = pd.read_csv(f"{ROOT}/train/samples.csv", encoding="utf-8-sig")
va = pd.read_csv(f"{ROOT}/validation/samples.csv", encoding="utf-8-sig")
counts = {n: d.target_snr_db.value_counts().reindex(BINS, fill_value=0) for n, d in
          (("train", tr), ("validation", va), ("train+validation", pd.concat([tr, va])))}
W = {n: (c / c.sum()).to_dict() for n, c in counts.items()}

e = pd.read_csv(f"{ROOT}/colab/results/31_err_tta/err_perclip.csv")
p = pd.read_csv(f"{ROOT}/colab/results/29_p2_v4/p2_perclip.csv")[["v4_idx", "a_asis", "b_peak0.9"]]
e = e.merge(p, on="v4_idx", how="left")
e["bin_clamp"] = e.snr_db.clip(0, 15).astype(float)  # -10,-5 -> 0 ; 20 -> 15
e["in_range"] = e.snr_db.isin(BINS)


def estimate(df, col, weights, mode):
    """weighted mean of per-bin means; mode 'clamp' uses clamped bins, 'inrange' drops SNRs outside 0..15."""
    d = df if mode == "clamp" else df[df.in_range]
    b = d.bin_clamp if mode == "clamp" else d.snr_db.astype(float)
    return sum(weights[k] * d.loc[(b == k) & d[col].notna(), col].mean() for k in BINS)


def boot(df, col, weights, mode, n=2000):
    vals = []
    for _ in range(n):
        s = df.iloc[rng.integers(0, len(df), len(df))]
        vals.append(estimate(s, col, weights, mode))
    return np.percentile(vals, [2.5, 97.5])


out = {}
w = W["train+validation"]
print("## 챌린지 SNR 분포 (target_snr_db)\n")
print("| 분할 | 0 dB | 5 dB | 10 dB | 15 dB | 합계 |\n|---|---|---|---|---|---|")
for n, c in counts.items():
    print(f"| {n} | " + " | ".join(f"{c[k]} ({c[k] / c.sum():.1%})" for k in BINS) + f" | {c.sum()} |")
print()

subsets = {"v4 600": e, "v4 482 (겹침 없음)": e[e.clean_for_team]}
print("## v4 재가중 추정 (가중치 = train+validation 분포)\n")
print("| 데이터 | 방식 | 출력 | 파일 수 | 재가중 추정 [95% CI] | v4 단순 평균 |\n|---|---|---|---|---|---|")
rows = []
for sn, df in subsets.items():
    cols = [("z11a", "z11a"), ("P2 레벨 수정(피크 0.9)", "p2")]
    if sn.startswith("v4 482"):
        cols = [("z11a", "z11a"), ("P2 그대로(수정 전)", "a_asis"), ("P2 레벨 수정(피크 0.9)", "b_peak0.9")]
    for mode, mname in (("clamp", "A 묶기(−10,−5→0 / 20→15)"), ("inrange", "B 범위 안만(0~15)")):
        n_used = len(df) if mode == "clamp" else int(df.in_range.sum())
        for label, col in cols:
            est = estimate(df, col, w, mode)
            lo, hi = boot(df, col, w, mode, 1000)
            rows.append((sn, mode, label, est))
            print(f"| {sn} | {mname} | {label} | {n_used} | {est:.4f} [{lo:.4f}, {hi:.4f}] | {df[col].mean():.4f} |")
            out[f"{sn}|{mode}|{label}"] = est
print()

print("## 보정 (z11a 히든 3.291 기준)\n")
print("| 데이터 | 방식 | z11a 추정 | 차이(히든 − 추정) | 비율(히든 / 추정) | P2 레벨 수정 히든 예상(덧셈 / 비율) | P2 그대로 히든 예상(덧셈 / 비율) |\n|---|---|---|---|---|---|---|")
for sn, df in subsets.items():
    for mode, mname in (("clamp", "A 묶기"), ("inrange", "B 범위 안만")):
        z = out[f"{sn}|{mode}|z11a"]
        d, r = HIDDEN_Z11A - z, HIDDEN_Z11A / z
        pf = out[f"{sn}|{mode}|" + ("P2 레벨 수정(피크 0.9)")]
        pa = out.get(f"{sn}|{mode}|P2 그대로(수정 전)")
        fix = f"{pf + d:.3f} / {pf * r:.3f}"
        asis = f"{pa + d:.3f} / {pa * r:.3f}" if pa is not None else "-"
        print(f"| {sn} | {mname} | {z:.4f} | {d:+.4f} | {r:.4f} | {fix} | {asis} |")
        out[f"calib|{sn}|{mode}"] = dict(delta=d, ratio=r, p2fixed_add=pf + d, p2fixed_mul=pf * r)
print()

print("## SNR 구간별 평균 (v4 600, 레벨 수정 P2 / z11a)\n")
print("| SNR | 파일 | 챌린지 가중치(묶은 뒤) | P2 | z11a | P2−z11a |\n|---|---|---|---|---|---|")
for s, g in e.groupby("snr_db"):
    b = min(max(s, 0), 15)
    print(f"| {s} | {len(g)} | → {b} dB bin {w[b]:.1%} | {g.p2.mean():.3f} | {g.z11a.mean():.3f} | {g.p2.mean() - g.z11a.mean():+.3f} |")
print()

print("## −10 dB 약점의 중요도\n")
n0 = int((e.bin_clamp == 0).sum())
n10 = int((e.snr_db == -10).sum())
share = w[0] * n10 / n0
m10_p2 = e.loc[e.snr_db == -10, "p2"].mean()
p2_est = out["v4 600|clamp|P2 레벨 수정(피크 0.9)"]
print(f"- 챌린지에는 SNR < 0 dB 파일이 **0개**다(train 0 dB가 117개로 가장 낮다). 히든셋이 같은 분포라면 −10 dB 구간의 가중치는 0이다.")
print(f"- 묶기 A(−10, −5를 0 dB 구간에 합침)로 최대한 크게 보아도: 0 dB 구간 가중치 {w[0]:.1%} × 그 구간에서 −10 dB 파일 비율 {n10}/{n0} = **{share:.2%}**. 추정 점수에 대한 −10 dB 구간의 기여는 {share * m10_p2:.4f}점(전체 {p2_est:.3f}점의 {share * m10_p2 / p2_est:.1%})이다.")
print(f"- 즉 −10 dB 구간 P2 점수를 +0.10 올려도 히든 점수는 최대 **+{share * 0.10:.4f}**(방식 A), 방식 B에서는 +0이다.")
w15 = w[15]
print(f"- 비교: 15 dB 구간 가중치는 {w15:.1%}, 10 dB는 {w[10]:.1%}다. 같은 +0.10 개선이 10~15 dB 구간 전체에서 일어나면 +{(w[10] + w[15]) * 0.10:.4f}이다.")
print("\n## 민감도: 히든 점수 3.291을 SNR만으로 설명하려면 (v4 600, 방식 B 가중 + 저SNR 혼합)\n")
print("가정: 히든셋 = (1−f) × 챌린지 SNR 분포(0~15 dB) + f × 단일 저SNR 값. z11a 추정이 3.291이 되도록 f를 푼다.\n")
print("| 저SNR 값 | z11a 평균(v4) | f (히든 z11a=3.291) | P2 레벨 수정 히든 예상 | 이때 저SNR 구간의 점수 기여(P2) | 저SNR 구간 +0.10 개선 시 히든 점수 |\n|---|---|---|---|---|---|")
zB = out["v4 600|inrange|z11a"]
pB = out["v4 600|inrange|P2 레벨 수정(피크 0.9)"]
for low in (-10, -5):
    zl, pl = e.loc[e.snr_db == low, "z11a"].mean(), e.loc[e.snr_db == low, "p2"].mean()
    f = (zB - HIDDEN_Z11A) / (zB - zl)
    p_est = (1 - f) * pB + f * pl
    print(f"| {low} dB | {zl:.3f} | {f:.1%} | {p_est:.3f} | {f * pl:.3f} | +{f * 0.10:.3f} |")
    out[f"sens|{low}"] = dict(f=f, p2_hidden=p_est)
print("\n해석: 이 표는 '히든셋의 어려움이 전부 낮은 SNR 때문'이라는 극단적 가정이다. 실제 원인이 잡음 종류(처음 보는 잡음)라면 f는 0에 가깝다.")
json.dump({k: v for k, v in out.items()}, open(f"{ROOT}/colab/results/32_hidden/hidden_estimate.json", "w"), ensure_ascii=False, indent=1)
