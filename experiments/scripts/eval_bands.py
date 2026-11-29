"""튜닝 전후 주파수 대역별 영향 비교 (처음 보는 잡음 평가셋).

두 모델(기준, 튜닝본)을 같은 평가셋에 돌려, 대역별 로그 스펙트럼 거리(LSD, dB)와 클래스별 PESQ 변화를 낸다.
'튜닝 대상이 아닌 대역이 나빠지지 않으면서 PESQ가 오르는가'를 확인하는 용도.
사용: python eval_bands.py --infer_dir /content/submission --ood_dir .../08_ood_v2 --out .../bands.csv \
        --base e32=.../g_best --tuned t=.../g_best
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from pesq import pesq

BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000)]
q16 = lambda y: (np.clip(y, -1, 1) * 32767).astype(np.int16).astype(np.float32) / 32768


def band_lsd(clean, est, n_fft=512, hop=256):
    """대역별 평균 |log10 |S_clean| - log10 |S_est|| * 20 (dB). 음성이 있는 프레임(상위 50% 에너지)만."""
    win = torch.hann_window(n_fft)
    S = lambda x: torch.stft(torch.from_numpy(x), n_fft, hop, window=win, return_complex=True).abs() + 1e-6
    c, e = S(clean), S(est)
    keep = c.pow(2).sum(0) >= c.pow(2).sum(0).median()
    d = (20 * (torch.log10(c) - torch.log10(e)).abs())[:, keep]
    f = np.fft.rfftfreq(n_fft, 1 / 16000)
    return [float(d[torch.from_numpy((f >= lo) & (f < hi))].mean()) for lo, hi in BANDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer_dir", required=True, type=Path)
    ap.add_argument("--ood_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", required=True, help="이름=가중치")
    ap.add_argument("--tuned", required=True, help="이름=가중치")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    sys.path.insert(0, str(a.infer_dir))
    import infer

    arr = np.load(a.ood_dir / "ood_int16.npy").astype(np.float32) / 32768
    meta = pd.read_csv(a.ood_dir / "ood_samples.csv")
    noisy, clean = arr[:, 0], arr[:, 1]
    frames = []
    for spec in (a.base, a.tuned):
        name, path = spec.split("=", 1)
        model, h = infer.load_model(Path(path), a.infer_dir / "third_party/MP-SENet/config.json", a.device)
        est = np.stack([infer.enhance(model, h, x, a.device, 4) for x in noisy])
        del model
        p = Parallel(n_jobs=-1)(delayed(pesq)(16000, c, q16(e), "wb") for c, e in zip(clean, est))
        lsd = np.array([band_lsd(c, q16(e)) for c, e in zip(clean, est)])
        df = meta.assign(model=name, pesq=p)
        for i, (lo, hi) in enumerate(BANDS):
            df[f"lsd_{lo}_{hi}"] = lsd[:, i]
        frames.append(df)
        print(name, "PESQ", round(float(np.mean(p)), 4), "LSD", lsd.mean(0).round(2), flush=True)
    pd.concat(frames).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
