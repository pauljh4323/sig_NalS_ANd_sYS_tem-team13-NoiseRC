"""일반화 평가셋 v2: 학습에서 통째로 뺀 FSD50K 소리 종류(heldout)만 잡음으로 쓴다.

v1(babble+DEMAND 9종)보다 종류가 훨씬 많고(수십 종), 모든 종류가 학습·모델 선택 어디에도 쓰이지 않는다.
검증셋 clean 164개에 소리 종류를 돌아가며 배정하고 SNR {-10,-5,0,5,10,15,20} dB로 섞는다 (전체 RMS 기준).
1/4은 잡음에 잔향(RT60 0.3/0.6/0.9 s)을 입힌 조건('reverb'), 나머지는 'plain'.
결과: <out>/ood_int16.npy (N,2,48000)=[noisy, clean], ood_samples.csv(idx, noise=소리 종류, split=plain|reverb, snr_db, offset)
eval_ood.py 로 그대로 채점한다 (--ood_dir <out>). 보고는 평균과 함께 '소리 종류별 최저점'을 본다.
사용: python make_ood_eval_v2.py --data_dir /content/data --fsd .../external/cache_v3 --out .../results/08_ood_v2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

SR, LEN = 16000, 48000
SNRS = [-10, -5, 0, 5, 10, 15, 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--fsd", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    clean = np.load(args.data_dir / "validation_int16.npy")[:, 1].astype(np.float32) / 32768
    pool = np.load(args.fsd / "fsd_heldout_int16.npy")
    idx = pd.read_csv(args.fsd / "fsd_heldout_index.csv")
    labels = sorted(idx.label.unique())
    by_label = {l: idx[idx.label == l].reset_index(drop=True) for l in labels}
    rng = np.random.default_rng(args.seed)
    n = len(clean)
    # 소리 종류는 돌아가며, SNR은 7개를 균등하게 만든 뒤 종류와 독립적으로 섞음 (종류마다 SNR이 하나로 묶이지 않게)
    order = rng.permutation(len(labels))
    snrs = [SNRS[i % len(SNRS)] for i in range(n)]
    rng.shuffle(snrs)
    combo = [(labels[order[i % len(labels)]], snrs[i]) for i in range(n)]
    pairs, rows = [], []
    for i, (lab, snr) in enumerate(combo):
        r = by_label[lab].iloc[int(rng.integers(len(by_label[lab])))]
        z = pool[r.start:r.start + r.length].astype(np.float32) / 32768
        if len(z) < LEN:
            z = np.tile(z, -(-LEN // len(z)))
        o = int(rng.integers(0, len(z) - LEN + 1))
        seg = z[o:o + LEN]
        reverb = i % 4 == 3
        if reverb:
            L = int(rng.choice([0.3, 0.6, 0.9]) * SR)
            seg = fftconvolve(seg, rng.standard_normal(L) * np.exp(-6.9 * np.arange(L) / L))[:LEN].astype(np.float32)
        c = clean[i][:LEN]
        g = np.sqrt(np.mean(c ** 2)) / (np.sqrt(np.mean(seg ** 2)) * 10 ** (snr / 20) + 1e-12)
        noisy = c + g * seg
        peak = max(np.abs(noisy).max(), np.abs(c).max())
        s = 0.99 / peak if peak > 0.99 else 1.0
        pairs.append(np.stack([noisy * s, c * s]))
        rows.append({"idx": i, "noise": lab, "split": "reverb" if reverb else "plain", "snr_db": snr, "offset": o})
    arr = (np.clip(np.stack(pairs), -1, 1) * 32767).astype(np.int16)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "ood_int16.npy", arr)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "ood_samples.csv", index=False)
    print("saved", arr.shape, "| 소리 종류", df.noise.nunique(), "| split", df.split.value_counts().to_dict())
    print(pd.crosstab(df.split, df.snr_db))


if __name__ == "__main__":
    main()
