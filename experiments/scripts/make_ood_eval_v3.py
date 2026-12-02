"""평가셋 v3: 합성 잡음 16종 (어떤 모델도 클래스 단위로 본 적 없는 소리) x SNR -10..20 dB, 잡음 잔향 dry/reverb.

실제 녹음 평가셋(v1: DEMAND+babble, v2: FSD50K)을 보완해 '잡음 성격'을 체계적으로 넓힌다. 학습에는 쓰지 않는다.
주의: ft03(p_synth 사용)은 합성 잡음을 학습에 썼으므로 이 평가셋에서는 공정한 비교 대상이 아니다.
사용: python make_ood_eval_v3.py --data_dir /content/data --out results/10_ood_v3 [--per_noise 41]
출력: ood_int16.npy [N, (noisy, clean), 48000] int16, ood_samples.csv (segment_id, split, snr_db, noise)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

SR, N = 16000, 48000
SNRS = [-10, -5, 0, 5, 10, 15, 20]
T = np.arange(N) / SR
F = np.fft.rfftfreq(N, 1 / SR)
KINDS = ["white", "pink", "brown", "violet", "hum", "beeps", "siren", "low_band", "high_band", "am_pink",
         "clicks", "rain", "speech_shaped", "babble", "music_like", "engine"]


def _shaped(rng, power):
    """백색잡음에 f^power 스펙트럼 기울기 (50 Hz 미만은 평탄: 들리지 않는 초저주파가 전력을 지배하지 않게)."""
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(N)) * np.maximum(F, 50) ** power, N)


def _band(rng, lo, hi):
    spec = np.fft.rfft(rng.standard_normal(N))
    spec[(F < lo) | (F > hi)] = 0
    return np.fft.irfft(spec, N)


def _clicks(rng, per_sec, tau_ms):
    z = np.zeros(N)
    k = max(1, int(per_sec * N / SR))
    z[rng.integers(0, N, k)] = rng.standard_normal(k)
    tau = tau_ms * 1e-3 * SR
    return fftconvolve(z, np.exp(-np.arange(int(5 * tau)) / tau))[:N]


def _harmonics(f0, amp_decay=1.0, n_harm=8):
    return sum(np.sin(2 * np.pi * f0 * h * T) / h ** amp_decay for h in range(1, n_harm + 1) if f0 * h < 7800)


def make_noise(kind, rng, speech):
    """speech: 이 클립을 뺀 다른 clean 발화들 [M, N] (babble, speech_shaped 용)."""
    if kind == "white":
        return rng.standard_normal(N)
    if kind in ("pink", "brown", "violet"):
        return _shaped(rng, {"pink": -0.5, "brown": -1.0, "violet": 1.0}[kind])
    if kind == "hum":
        f0 = float(rng.choice([50, 60, 100, 120]))
        return 0.02 * rng.standard_normal(N) + _harmonics(f0)
    if kind == "beeps":
        gate = (np.sin(2 * np.pi * rng.uniform(1, 4) * T) > 0).astype(float)
        return np.sin(2 * np.pi * rng.uniform(800, 3500) * T) * gate + 0.01 * rng.standard_normal(N)
    if kind == "siren":
        f = 900 + 500 * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * T)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.01 * rng.standard_normal(N)
    if kind == "low_band":
        return _band(rng, 100, 1000)
    if kind == "high_band":
        return _band(rng, 3000, 7500)
    if kind == "am_pink":
        return _shaped(rng, -0.5) * (1 + 0.9 * np.sin(2 * np.pi * rng.uniform(2, 8) * T + rng.uniform(0, 6.28)))
    if kind == "clicks":
        return _clicks(rng, rng.uniform(8, 40), rng.uniform(0.3, 3)) + 0.01 * rng.standard_normal(N)
    if kind == "rain":
        return _clicks(rng, rng.uniform(400, 1500), 0.2) + 0.05 * _band(rng, 2000, 7500)
    if kind == "speech_shaped":
        avg = np.sqrt(np.mean(np.abs(np.fft.rfft(speech, axis=1)) ** 2, axis=0))
        return np.fft.irfft(np.fft.rfft(rng.standard_normal(N)) * avg, N)
    if kind == "babble":
        return sum(speech[j] / max(np.sqrt(np.mean(speech[j] ** 2)), 1e-6) for j in rng.choice(len(speech), 6, replace=False))
    if kind == "music_like":
        z = np.zeros(N)
        for _ in range(int(rng.integers(3, 6))):
            f0 = 110 * 2 ** (int(rng.integers(0, 36)) / 12)
            z += np.exp(-(T % rng.uniform(0.4, 1.0)) * rng.uniform(2, 6)) * _harmonics(f0, n_harm=5)
        return z
    if kind == "engine":
        f0 = rng.uniform(30, 120) * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.2, 1) * T))
        ph = 2 * np.pi * np.cumsum(f0) / SR
        return sum(np.sin(h * ph) / h for h in range(1, 12)) + 0.015 * _shaped(rng, -1.0)
    raise ValueError(kind)


def reverb(rng, z):
    length = int(rng.uniform(0.3, 0.8) * SR)
    return fftconvolve(z, rng.standard_normal(length) * np.exp(-6.9 * np.arange(length) / length))[:N]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per_noise", type=int, default=41)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    clean_all = np.load(a.data_dir / "validation_int16.npy")[:, 1].astype(np.float64) / 32768
    rng = np.random.default_rng(a.seed)
    rows, pairs = [], []
    for ki, kind in enumerate(KINDS):
        for k in range(a.per_noise):
            i = int(rng.integers(len(clean_all)))
            c = clean_all[i]
            z = make_noise(kind, rng, np.delete(clean_all, i, axis=0))
            wet = k % 2 == 1
            if wet:
                z = reverb(rng, z)
            snr = SNRS[(k + ki) % len(SNRS)]
            y = c + np.sqrt(np.mean(c ** 2) / (max(np.mean(z ** 2), 1e-12) * 10 ** (snr / 10))) * z
            g = min(1.0, 0.95 / max(np.abs(y).max(), np.abs(c).max()))       # 클리핑 방지: noisy·clean 같은 배율
            pairs.append(np.stack([y * g, c * g]))
            rows.append({"segment_id": f"{kind}_{k:03d}", "split": "reverb" if wet else "dry", "snr_db": snr, "noise": kind})
    arr = (np.clip(np.stack(pairs), -1, 1) * 32767).astype(np.int16)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "ood_int16.npy", arr)
    pd.DataFrame(rows).to_csv(a.out / "ood_samples.csv", index=False)
    print("saved", arr.shape, "| 종류", len(KINDS), "| SNR 분포", pd.Series([r["snr_db"] for r in rows]).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
