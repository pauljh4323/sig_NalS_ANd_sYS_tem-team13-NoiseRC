"""앙상블 가중치 탐색 (학습 없음): e32(E) · 팀원 BiGRU(T) · 사전학습 DNS(D) 의 가중 기하평균.

  mag = |E|^a · |T|^b · |D|^c  (a+b+c = 1), 위상은 E. T·D 는 먼저 E 의 RMS 에 맞춘다.
모델 출력은 /content/ens_cache 에 저장해 두고(로컬 디스크) 다시 탐색할 때 재추론하지 않는다.
선택 원칙: 평가셋별 평균의 '평균'(평가셋마다 클립 수가 달라 한 셋이 지배하지 않게)과 최악 평가셋 점수를 함께 본다.
사용: python ens_search.py --out results/11_ensemble --sets validation v1 v2 v3 v4 --csv search.csv
출력: <out>/<csv> (클립별 PESQ: 결합 이름마다 한 열), 마지막에 평가셋별 평균표
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from ens_eval import SETS, rms, run_all  # noqa: E402
from eval_ood import score  # noqa: E402
from eval_team13 import load_method  # noqa: E402

C = Path(__file__).parent
CACHE = Path("/content/ens_cache")
N_FFT, HOP = 512, 256
COMBOS = {  # 이름: (a: E, b: T, c: D). 위상은 항상 E 이므로 Tmag/Dmag 는 '단독 출력'이 아니다(순수 단독 점수는 pure_models.csv)
    "E": (1, 0, 0), "Tmag": (0, 1, 0), "Dmag": (0, 0, 1),
    "ET_50": (.5, .5, 0), "ET_60": (.6, .4, 0), "ET_40": (.4, .6, 0),
    "ETD_433": (.4, .3, .3), "ETD_442": (.4, .4, .2), "ETD_333": (1 / 3, 1 / 3, 1 / 3), "ETD_532": (.5, .3, .2),
}


def stft(x):
    return torch.stft(torch.from_numpy(x.astype(np.float32)), N_FFT, HOP, window=torch.hann_window(N_FFT), return_complex=True)


def combine(E, T, D, w):
    a, b, c = w
    SE = stft(E)
    mag = SE.abs() ** a
    if b:
        mag = mag * stft(T).abs() ** b
    if c:
        mag = mag * stft(D).abs() ** c
    y = torch.istft(torch.polar(mag, torch.angle(SE)), N_FFT, HOP, window=torch.hann_window(N_FFT), length=len(E))
    return y.numpy()


def outputs(name, noisy, args, dev):
    """세 모델 출력 (E, T, D) 캐시 포함. T, D 는 E 레벨에 맞춰 저장."""
    f = CACHE / f"{name}.npz"
    if f.is_file():
        z = np.load(f)
        return z["E"], z["T"], z["D"]
    import infer
    mE, h = infer.load_model(Path(args.e32), Path(args.infer_dir) / "third_party/MP-SENet/config.json", dev)
    E = np.stack(run_all(f"{name} e32 추론", lambda x: infer.enhance(mE, h, x, dev, 4), noisy))
    del mE
    mD, hD = infer.load_model(Path(args.dns), Path(args.infer_dir) / "third_party/MP-SENet/config.json", dev)
    D = np.stack(run_all(f"{name} DNS 추론", lambda x: infer.enhance(mD, hD, x, dev, 1), noisy))
    del mD
    team = load_method()
    T = np.stack(run_all(f"{name} 팀원 추론", lambda x: np.asarray(team(x.astype(np.float64), 16000))[: len(x)],
                         noisy)).astype(np.float32)
    T = np.stack([t * rms(e) / rms(t) for e, t in zip(E, T)])
    D = np.stack([d * rms(e) / rms(d) for e, d in zip(E, D)])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, E=E, T=T, D=D)
    return E, T, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS))
    ap.add_argument("--csv", default="search.csv")
    ap.add_argument("--e32", default=str(C / "runs/ft02_dns_ext/g_best"))
    ap.add_argument("--dns", default=str(C / "third_party/MP-SENet/best_ckpt/g_best_dns"))
    ap.add_argument("--infer_dir", default="/content/submission")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, a.infer_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frames = []
    for k, name in enumerate(a.sets, 1):
        print(f"[{k}/{len(a.sets)}] {name}", flush=True)                      # status.py 진행 막대용
        d = SETS[name]
        arr = np.load(d / "ood_int16.npy").astype(np.float32) / 32768
        meta = pd.read_csv(d / "ood_samples.csv")
        noisy, clean = arr[:, 0], arr[:, 1]
        E, T, D = outputs(name, noisy, a, dev)
        res = {}
        for cname, w in COMBOS.items():
            y = np.stack(run_all(f"{name} 결합 {cname}", lambda z, w=w: combine(*z, w), list(zip(E, T, D)), every=100))
            res[f"pesq_{cname}"] = score(clean, y)[0]
        frames.append(meta.assign(set=name, idx=np.arange(len(meta)), **res))
        print(name, {k2[5:]: round(float(v.mean()), 4) for k2, v in res.items()}, flush=True)
        pd.concat(frames).to_csv(a.out / a.csv, index=False)
    df = pd.concat(frames)
    tab = df.groupby("set")[[c for c in df.columns if c.startswith("pesq_")]].mean().T
    tab["mean"], tab["worst"] = tab.mean(axis=1), tab.min(axis=1)
    print(tab.round(3).sort_values("mean", ascending=False).to_string(), flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
