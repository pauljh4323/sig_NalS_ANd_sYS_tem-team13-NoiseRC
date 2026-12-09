"""Which Hu file is the noise of each challenge sample? noise = noisy - clean (int16 -> float), vs. every Hu wav
(20 kHz -> 16 kHz, circularly tiled so that any start offset is searched), normalised cross-correlation maximum over
all offsets (sign ignored). Original Hu files are not modified.

usage: python match_hu.py <for_claude dir> <hu dir> <out dir>
out  : match_per_sample.csv (one row per Nonspeech sample), match_tables.md
"""
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import fft
from scipy.signal import resample_poly

ROOT, HU, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SR, N = 16000, 48000
M = 1 << 18  # FFT length >= N + longest Hu file (8.78 s = 140.5k samples) + N


def load_hu():
    files = {}
    for p in sorted(HU.glob("*/*.wav")):
        num = int(re.search(r"[nN](\d+)\.wav$", p.name).group(1))
        x, sr = sf.read(str(p), dtype="float64")
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
        files[f"{p.parent.name}/{p.name}"] = (num, x)
    return files


def tile_to(x, length):
    reps = int(np.ceil(length / len(x))) + 1
    return np.tile(x, reps)[:length]


hu = load_hu()
print("Hu files", len(hu), "numbers", len({v[0] for v in hu.values()}), flush=True)
names = list(hu)
T, E, LAG = [], [], []
for k in names:
    x = hu[k][1]
    t = tile_to(x, N + len(x))
    t2 = np.concatenate([[0.0], np.cumsum(t ** 2)])
    T.append(fft.rfft(t, M))
    E.append(t2)
    LAG.append(len(x))  # valid start offsets 0..len(x)-1 (circular)


def best_corr(n_fft, n_norm, i):
    c = fft.irfft(T[i] * np.conj(n_fft), M)[:LAG[i]]
    win = E[i][N:N + LAG[i]] - E[i][:LAG[i]]
    ncc = np.abs(c) / (n_norm * np.sqrt(np.maximum(win, 1e-12)))
    j = int(np.argmax(ncc))
    return float(ncc[j]), j


rows = []
for split in ("train", "validation"):
    m = pd.read_csv(ROOT / split / "samples.csv", encoding="utf-8-sig")
    m = m[m.noise_collection == "Nonspeech"]
    for r in m.itertuples(index=False):
        c, _ = sf.read(str(ROOT / r.clean_path), dtype="float64")
        nz, _ = sf.read(str(ROOT / r.noisy_path), dtype="float64")
        n = (nz - c)
        nn = float(np.linalg.norm(n))
        nf = fft.rfft(n, M)
        res = [best_corr(nf, nn, i) for i in range(len(names))]
        order = np.argsort([-v[0] for v in res])
        top = order[0]
        other = next(i for i in order[1:] if hu[names[i]][0] != hu[names[top]][0])
        code = int(r.noise_code[1:])
        rows.append(dict(split=split, segment_id=r.segment_id, noise_code=r.noise_code, code_num=code,
                         best_file=names[top], best_num=hu[names[top]][0], best_corr=res[top][0], best_lag=res[top][1],
                         second_num=hu[names[other]][0], second_corr=res[other][0],
                         code_file_corr=max(v[0] for v, k in zip(res, names) if hu[k][0] == code),
                         match=hu[names[top]][0] == code, snr=r.target_snr_db))
    print(split, "done", len(rows), flush=True)

d = pd.DataFrame(rows)
d.to_csv(OUT / "match_per_sample.csv", index=False)

lines = []
lines.append("### 전체\n")
lines.append("| 분할 | 샘플 수 | 최고 상관 Hu 번호 = 코드 번호 | 일치율 | 최고 상관 중앙값 | 5% 분위 | 최고 − 2위(다른 번호) 중앙값 |\n|---|---|---|---|---|---|---|")
for s, g in list(d.groupby("split")) + [("합계", d)]:
    lines.append(f"| {s} | {len(g)} | {int(g.match.sum())} | {g.match.mean():.1%} | {g.best_corr.median():.3f} | {g.best_corr.quantile(.05):.3f} | {(g.best_corr - g.second_corr).median():.3f} |")
lines.append("\n### 상관 구간별 (합계)\n")
lines.append("| 최고 상관 | 샘플 수 | 일치 |\n|---|---|---|")
for lo, hi in ((0.95, 1.01), (0.8, 0.95), (0.5, 0.8), (0.0, 0.5)):
    g = d[(d.best_corr >= lo) & (d.best_corr < hi)]
    lines.append(f"| {lo:.2f} ~ {min(hi, 1.0):.2f} | {len(g)} | {int(g.match.sum())} |")
lines.append("\n### 코드별 (train + validation)\n")
lines.append("| 코드 | 샘플 수 | 일치 | 최고 상관 중앙값 | 최고 상관 최소 | 코드 번호 파일과의 상관 최소 | 일치하지 않은 경우의 최고 번호 |\n|---|---|---|---|---|---|---|")
for code, g in d.groupby("noise_code"):
    mis = sorted(g[~g.match].best_num.unique())
    lines.append(f"| {code} | {len(g)} | {int(g.match.sum())}/{len(g)} | {g.best_corr.median():.3f} | {g.best_corr.min():.3f} | {g.code_file_corr.min():.3f} | {mis if mis else '-'} |")
(OUT / "match_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:12]))
