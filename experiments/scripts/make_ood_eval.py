"""일반화(처음 보는 잡음) 평가셋 v1 생성.

검증셋의 clean 164개에 챌린지 학습 데이터에 쓰이지 않은 외부 잡음을 섞는다.
  - NOISEX-92 babble (SPIB, 학습 데이터에 없는 유일한 NOISEX 잡음)
  - DEMAND 16 kHz 8개 환경 (Zenodo 1227121, CC BY 4.0)
SNR은 {-5,0,5,10,15} dB (학습 범위 0~15를 양쪽으로 넓힘). 전체 RMS 기준.
결과: <out>/ood_int16.npy (N,2,48000)=[noisy, clean], ood_samples.csv. 외부 파일은 --ext 에 내려받는다.
"""
import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import soundfile as sf
from scipy.signal import resample_poly

SR, LEN = 16000, 48000
DEMAND = ["DWASHING", "PRESTO", "OMEETING", "PCAFETER", "STRAFFIC", "TCAR", "NRIVER", "SPSQUARE"]
SNRS = [-5, 0, 5, 10, 15]
# 후보·후처리 강도는 dev 잡음으로 고르고, final 잡음은 마지막 확인에만 쓴다 (final 잡음은 학습에도 쓰지 않는다)
DEV = {"babble", "DWASHING", "PRESTO", "OMEETING", "PCAFETER"}


# Zenodo는 브라우저 User-Agent(Mozilla/5.0)를 403으로 거부함
def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "colab-research/1.0"}), timeout=120).read()


def demand_links():
    meta = json.loads(fetch("https://zenodo.org/api/records/1227121"))
    return {f["key"]: f["links"]["self"] for f in meta["files"]}


def load_noises(ext):
    ext.mkdir(parents=True, exist_ok=True)
    noises = {}
    f = ext / "babble.mat"
    if not f.is_file():
        f.write_bytes(fetch("http://spib.linse.ufsc.br/data/noise/babble.mat"))
    x = scipy.io.loadmat(f)["babble"][:, 0]
    noises["babble"] = resample_poly(x / np.abs(x).max(), 800, 999).astype(np.float32)   # 19.98 kHz -> 16 kHz
    for name in DEMAND:
        f = ext / f"{name}_ch01.wav"
        if not f.is_file():
            z = zipfile.ZipFile(io.BytesIO(fetch(demand_links()[f"{name}_16k.zip"])))
            member = next(n for n in z.namelist() if n.endswith("ch01.wav"))
            f.write_bytes(z.read(member))
        x, sr = sf.read(f, dtype="float32")
        assert sr == SR, (name, sr)
        noises[name] = x
    return noises


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--ext", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    clean = np.load(args.data_dir / "validation_int16.npy")[:, 1].astype(np.float32) / 32768
    noises = load_noises(args.ext)
    names = sorted(noises)
    rng = np.random.default_rng(args.seed)
    n = len(clean)
    # 잡음 종류와 SNR을 최대한 균등하게 배정
    # i % 9 로 잡음을, (i // 9) % 5 로 SNR을 돌려 45개 조합(잡음 9 x SNR 5)이 정확히 한 바퀴씩 돌게 함
    combo = [(names[i % len(names)], SNRS[(i // len(names)) % len(SNRS)]) for i in range(n)]
    rng.shuffle(combo)
    out_pairs, rows = [], []
    for i, (name, snr) in enumerate(combo):
        nz = noises[name]
        # 거의 무음인 구간(RMS <= 1e-4)은 피해서 선택
        for _ in range(50):
            o = int(rng.integers(0, len(nz) - LEN))
            seg = nz[o:o + LEN]
            if np.sqrt(np.mean(seg ** 2)) > 1e-4:
                break
        c = clean[i][:LEN]
        g = np.sqrt(np.mean(c ** 2)) / (np.sqrt(np.mean(seg ** 2)) * 10 ** (snr / 20) + 1e-12)
        noisy = c + g * seg
        peak = max(np.abs(noisy).max(), np.abs(c).max())
        s = 0.99 / peak if peak > 0.99 else 1.0
        out_pairs.append(np.stack([noisy * s, c * s]))
        rows.append({"idx": i, "noise": name, "split": "dev" if name in DEV else "final", "snr_db": snr, "offset": o})
    arr = (np.clip(np.stack(out_pairs), -1, 1) * 32767).astype(np.int16)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "ood_int16.npy", arr)
    pd.DataFrame(rows).to_csv(args.out / "ood_samples.csv", index=False)
    print("saved", arr.shape, "| noises", names)
    print(pd.crosstab(pd.DataFrame(rows).noise, pd.DataFrame(rows).snr_db))


if __name__ == "__main__":
    main()
