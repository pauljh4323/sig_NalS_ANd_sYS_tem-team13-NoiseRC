"""내려받은 외부 데이터를 16 kHz 모노 int16 배열로 압축해 Drive에 보관한다 (런타임이 바뀌어도 바로 학습에 쓸 수 있게).

출력(--out):
  noise_pool_int16.npy + noise_pool_index.csv (source,file,start,length)  # 소스별 파일을 이어 붙인 1차원 배열
  speech_ext_int16.npy (N,64000) + speech_ext_index.csv (speaker,file)    # LibriSpeech 4초 구간
평가용 잡음(NOISEX babble, DEMAND 평가용 8곳)은 풀에 넣지 않는다.
사용: python prep_ext_data.py --src /content/ext_data --demand /content/ext_train --out .../colab/external/cache
"""
import argparse
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
NOISE_RMS, SPEECH_RMS = 0.05, 0.06       # 파일별 RMS 정규화 (혼합 시 SNR로 다시 스케일하므로 절대 크기는 무관)


def read16(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def to_i16(x, rms):
    x = x / max(float(np.sqrt(np.mean(x ** 2))), 1e-6) * rms
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def trim_silence(x, thr=1e-3):
    idx = np.flatnonzero(np.abs(x) > thr)
    return x[idx[0]:idx[-1] + 1] if len(idx) else x[:0]


def noise_files(args):
    src = args.src
    for f in sorted((src / "musan").rglob("noise/**/*.wav")):
        yield "musan", f.name, read16(f)
    for f in sorted((src / "esc50").rglob("audio/*.wav")):
        x = trim_silence(read16(f))                                   # ESC-50은 무음으로 패딩된 클립이 많음
        if len(x) >= SR:
            yield "esc50", f.name, x
    for f in sorted((src / "noisex").glob("*.mat")):
        assert f.stem != "babble", "babble은 평가용"
        x = scipy.io.loadmat(f)[f.stem][:, 0].astype(np.float32)
        yield "noisex", f.name, resample_poly(x, 800, 999).astype(np.float32)   # 19.98 kHz -> 16 kHz
    for f in sorted(args.demand.glob("*_ch01.wav")):
        yield "demand_train", f.name, read16(f)
    wham = sorted(p for p in (src / "wham_noise").rglob("*.wav") if "/tr/" in p.as_posix()) or sorted((src / "wham_noise").rglob("*.wav"))
    rng = np.random.default_rng(0)
    budget = args.wham_hours * 3600 * SR
    for k in rng.permutation(len(wham)):
        if budget <= 0:
            break
        x = read16(wham[k])
        budget -= len(x)
        yield "wham", wham[k].name, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--demand", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--wham_hours", type=float, default=3.0)
    ap.add_argument("--utt_per_speaker", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    chunks, rows, pos = [], [], 0
    for source, name, x in noise_files(args):
        if len(x) < SR or not np.isfinite(x).all():
            continue
        a = to_i16(x, NOISE_RMS)
        chunks.append(a)
        rows.append({"source": source, "file": name, "start": pos, "length": len(a)})
        pos += len(a)
        if len(rows) % 200 == 0:
            print("noise files", len(rows), f"{pos / SR / 3600:.2f} h", flush=True)
    np.save(args.out / "noise_pool_int16.npy", np.concatenate(chunks))
    idx = pd.DataFrame(rows)
    idx.to_csv(args.out / "noise_pool_index.csv", index=False)
    print(idx.groupby("source").length.agg(files="size", hours=lambda s: round(s.sum() / SR / 3600, 2)).to_string(), flush=True)

    rng = np.random.default_rng(args.seed)
    seg, clips, srows = 4 * SR, [], []
    for spk in sorted((args.src / "librispeech").rglob("train-clean-100/*")):
        files = sorted(spk.rglob("*.flac"))
        for k in rng.permutation(len(files))[:args.utt_per_speaker]:
            try:
                x = read16(files[k])
            except sf.LibsndfileError:                                # 중간에 끊긴 압축 해제로 손상된 파일은 건너뜀
                continue
            if len(x) < seg:
                continue
            for _ in range(20):                                       # 음성이 충분히 있는 구간 선택
                o = int(rng.integers(0, len(x) - seg + 1))
                w = x[o:o + seg]
                if np.sqrt(np.mean(w ** 2)) > 0.01:
                    clips.append(to_i16(w, SPEECH_RMS))
                    srows.append({"speaker": spk.name, "file": files[k].name})
                    break
    if clips:                                                      # LibriSpeech가 아직 없으면 음성은 건너뜀
        np.save(args.out / "speech_ext_int16.npy", np.stack(clips))
        pd.DataFrame(srows).to_csv(args.out / "speech_ext_index.csv", index=False)
    print("speech clips", len(clips), "| speakers", len({r["speaker"] for r in srows}), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
