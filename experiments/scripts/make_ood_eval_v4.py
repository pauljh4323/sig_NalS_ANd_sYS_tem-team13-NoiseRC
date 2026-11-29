"""평가셋 v4: 실제 녹음 잡음 3개 코퍼스 (WHAM! tt, UrbanSound8K, FSDnoisy18k test) x SNR -10..20 dB.

v3(합성)·v2(FSD50K)·v1(DEMAND)과 달리 학습·팀원 학습 어디에도 쓰이지 않은 새 녹음이다. 학습에 쓰지 않는다.
Freesound 출처(UrbanSound8K, FSDnoisy18k)는 학습 풀(ESC-50)과 같은 원본 클립일 수 있어 Freesound ID로 겹치는 것을 제외한다.
정답은 검증셋 clean 발화. 잡음은 클래스별로 돌려 가며 뽑고, 3초 창은 에너지가 있는 구간만 쓴다.
사용: python make_ood_eval_v4.py --ext /content/ext_test --data_dir /content/data --pool_index <noise_pool_index.csv> --out results/12_ood_v4
출력: ood_int16.npy [N, (noisy, clean), 48000] int16, ood_samples.csv (segment_id, split, snr_db, noise, source_file)
"""
import argparse
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

SR, N = 16000, 48000
SNRS = [-10, -5, 0, 5, 10, 15, 20]
MIN_RMS = 2e-3          # 이보다 조용한 창은 잡음으로 쓰지 않는다 (무음 구간 방지)
URBAN_CLASSES = {0: "air_conditioner", 1: "car_horn", 2: "children_playing", 3: "dog_bark", 4: "drilling",
                 5: "engine_idling", 6: "gun_shot", 7: "jackhammer", 8: "siren", 9: "street_music"}


def load16k(path):
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x


def window(rng, x):
    """x에서 3초 창 하나. 짧으면 반복해서 채우고, 너무 짧거나 조용하면 None."""
    if len(x) < SR:
        return None
    if len(x) < N:
        x = np.tile(x, int(np.ceil(N / len(x))))
    starts = rng.integers(0, len(x) - N + 1, 12)
    best = max(starts, key=lambda s: np.sqrt(np.mean(x[s:s + N] ** 2)))
    w = x[best:best + N]
    return w if np.sqrt(np.mean(w ** 2)) >= MIN_RMS else None


def esc50_ids(index_csv):
    d = pd.read_csv(index_csv)
    return {f.split("-")[1] for f in d.loc[d.source == "esc50", "file"]}


def list_wham(ext):
    return [(p, "wham") for p in sorted((ext / "wham_tt").rglob("*.wav")) if "/tt/" in p.as_posix()]


def list_urban(ext, banned):
    out = []
    for p in sorted((ext / "urbansound8k").rglob("*.wav")):
        parts = p.stem.split("-")
        if parts[0] in banned or len(parts) < 2 or not parts[1].isdigit():
            continue
        out.append((p, URBAN_CLASSES.get(int(parts[1]), parts[1])))
    return out


def list_fsdnoisy(ext, banned):
    meta = pd.read_csv(next((ext / "fsdnoisy18k").rglob("test.csv")))
    root = ext / "fsdnoisy18k" / "FSDnoisy18k.audio_test"
    return [(root / r.fname, r.label) for r in meta.itertuples() if Path(r.fname).stem not in banned]


def pick(rng, items, n):
    """클래스별 라운드로빈으로 n개 (클래스 안에서는 무작위 파일)."""
    by = {}
    for p, c in items:
        by.setdefault(c, []).append(p)
    for v in by.values():
        rng.shuffle(v)
    out, k = [], 0
    classes = sorted(by)
    while len(out) < n and k < max(map(len, by.values())):          # 파일이 남아 있는 동안만 (클래스 1개여도 n개까지)
        for c in classes:
            if len(out) < n and by[c]:
                out.append((by[c][k % len(by[c])], c))
        k += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True, type=Path)
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--pool_index", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per_source", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    banned = esc50_ids(a.pool_index)
    clean_all = np.load(a.data_dir / "validation_int16.npy", mmap_mode="r")[:, 1].astype(np.float64) / 32768
    rng = np.random.default_rng(a.seed)
    sources = {"wham": list_wham(a.ext), "urbansound8k": list_urban(a.ext, banned),
               "fsdnoisy18k": list_fsdnoisy(a.ext, banned)}
    rows, pairs = [], []
    for si, (src, items) in enumerate(sources.items()):
        print(f"{src}: 후보 {len(items)}개 (ESC-50 겹침 제외 후)", flush=True)
        made = 0
        for path, cls in pick(rng, items, a.per_source * 2):
            if made >= a.per_source:
                break
            z = window(rng, load16k(path))
            if z is None:
                continue
            c = clean_all[int(rng.integers(len(clean_all)))]
            snr = SNRS[(made + si) % len(SNRS)]
            y = c + np.sqrt(np.mean(c ** 2) / (max(np.mean(z ** 2), 1e-12) * 10 ** (snr / 10))) * z
            g = min(1.0, 0.95 / max(np.abs(y).max(), np.abs(c).max()))
            pairs.append(np.stack([y * g, c * g]))
            rows.append({"segment_id": f"{src}_{made:03d}", "split": src, "snr_db": snr, "noise": f"{src}:{cls}",
                         "source_file": path.name})
            made += 1
        print(f"  {src}: {made}개 생성 ({len({r['noise'] for r in rows if r['split'] == src})}종)", flush=True)
    arr = (np.clip(np.stack(pairs), -1, 1) * 32767).astype(np.int16)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "ood_int16.npy", arr)
    pd.DataFrame(rows).to_csv(a.out / "ood_samples.csv", index=False)
    print("saved", arr.shape, "SNR", pd.Series([r["snr_db"] for r in rows]).value_counts().sort_index().to_dict(), flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
