"""우리 e32 + 팀원 BiGRU 앙상블 측정 (학습 없음). 클립별 PESQ를 저장해 선택·가중 규칙은 로컬에서 분석한다.

결합 방식
  wave   : 파형 평균 (팀원 출력을 e32 출력에 지연·부호·레벨 정렬한 뒤 0.5/0.5)
  geo    : STFT 크기의 기하평균(sqrt(|E||T|)), 위상은 e32
  arith  : STFT 크기의 산술평균, 위상은 e32
  snr_est: 입력 SNR 추정치 = e32 출력 기준 10log10(|출력|^2 / |입력-출력|^2)  (정답 불필요: 규칙에 쓸 수 있는 신호)
팀원 출력은 입력 레벨 정규화(rms_norm) 때문에 레벨이 다르므로, 모든 결합 전에 e32 출력 RMS에 맞춘다.
사용: python ens_eval.py --out results/11_ensemble   (평가셋 경로는 아래 SETS)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).parent))
from eval_ood import score  # noqa: E402
from eval_team13 import load_method  # noqa: E402

C = Path(__file__).parent
SETS = {"validation": Path("/content/val_eval"), "v1": C / "results/06_ood_eval", "v2": C / "results/08_ood_v2",
        "v3": C / "results/10_ood_v3", "v4": C / "results/12_ood_v4"}
N_FFT, HOP = 512, 256


def align(ref, x, maxlag=800):
    """x를 ref에 맞추는 지연(표본)과 부호를 교차상관으로 찾아 적용."""
    c = fftconvolve(ref, x[::-1], mode="full")
    mid = len(x) - 1
    seg = c[mid - maxlag: mid + maxlag + 1]
    k = int(np.argmax(np.abs(seg)))
    lag, sign = k - maxlag, float(np.sign(seg[k]) or 1.0)
    out = np.zeros_like(x)
    if lag > 0:
        out[lag:] = x[:-lag]
    elif lag < 0:
        out[:lag] = x[-lag:]
    else:
        out = x.copy()
    return sign * out, lag, sign


def stft(x):
    return torch.stft(torch.from_numpy(x.astype(np.float32)), N_FFT, HOP, window=torch.hann_window(N_FFT), return_complex=True)


def mag_combine(e, t, mode):
    E, T = stft(e), stft(t)
    mag = torch.sqrt(E.abs() * T.abs()) if mode == "geo" else 0.5 * (E.abs() + T.abs())
    y = torch.istft(torch.polar(mag, torch.angle(E)), N_FFT, HOP, window=torch.hann_window(N_FFT), length=len(e))
    return y.numpy()


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def run_all(label, fn, items, every=25):
    """fn 을 items 에 적용하며 'label k/n' 을 로그에 남긴다 (status.py 진행 막대가 마지막 k/n 을 읽음)."""
    out = []
    for i, x in enumerate(items, 1):
        out.append(fn(x))
        if i % every == 0 or i == len(items):
            print(f"  {label} {i}/{len(items)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS), help="측정할 평가셋")
    ap.add_argument("--csv", default="perclip.csv", help="out 폴더 안 결과 파일 이름")
    ap.add_argument("--e32", default=str(C / "runs/ft02_dns_ext/g_best"))
    ap.add_argument("--infer_dir", default="/content/submission")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, a.infer_dir)
    import infer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, h = infer.load_model(Path(a.e32), Path(a.infer_dir) / "third_party/MP-SENet/config.json", dev)
    team = load_method()
    frames = []
    for k_set, name in enumerate(a.sets, 1):
        d = SETS[name]
        print(f"[{k_set}/{len(a.sets)}] {name}", flush=True)          # status.py 진행 막대용
        arr = np.load(d / "ood_int16.npy").astype(np.float32) / 32768
        meta = pd.read_csv(d / "ood_samples.csv")
        noisy, clean = arr[:, 0], arr[:, 1]
        E = np.stack(run_all(f"{name} e32 추론", lambda x: infer.enhance(model, h, x, dev, 4), noisy))
        T = np.stack(run_all(f"{name} 팀원 추론", lambda x: np.asarray(team(x.astype(np.float64), 16000))[: len(x)],
                             noisy)).astype(np.float32)
        T = np.stack([t * rms(e) / rms(t) for e, t in zip(E, T)])                       # 레벨 정렬
        al = [align(e, t) for e, t in zip(E, T)]
        lags = np.array([x[1] for x in al])
        signs = np.array([x[2] for x in al])
        print(f"{name}: 팀원-e32 지연 중앙값 {np.median(lags):.0f} 표본, 범위 {lags.min()}~{lags.max()}, "
              f"부호 반전 {int((signs < 0).sum())}개 (전체 {len(signs)})", flush=True)
        W = np.stack([0.5 * e + 0.5 * x[0] for e, x in zip(E, al)])
        G = np.stack([mag_combine(e, t, "geo") for e, t in zip(E, T)])
        A = np.stack([mag_combine(e, t, "arith") for e, t in zip(E, T)])
        snr_est = [10 * np.log10(np.sum(e ** 2) / max(np.sum((x - e) ** 2), 1e-12)) for e, x in zip(E, noisy)]
        res = {k: score(clean, v)[0] for k, v in (("e32", E), ("team", T), ("wave", W), ("geo", G), ("arith", A))}
        df = meta.assign(set=name, idx=np.arange(len(meta)), snr_est=snr_est, lag=lags,
                         **{f"pesq_{k}": v for k, v in res.items()})
        frames.append(df)
        print(name, {k: round(float(v.mean()), 4) for k, v in res.items()}, flush=True)
        pd.concat(frames).to_csv(a.out / a.csv, index=False)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
