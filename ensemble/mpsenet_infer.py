"""챌린지 추론 스크립트: input/의 모든 WAV → output/에 같은 파일명, 16 kHz 모노, 같은 표본 수로 저장.

사용:
    python infer.py --input input --output output [--weights weights/g_best] [--device cuda|cpu] [--tta 4|8|1]

- 네트워크 접근 없음: 저장소에 포함된 모델 코드(third_party/MP-SENet)와 가중치만 사용합니다.
- 가중치 파일에 "batch_first": True 가 있으면 처음부터 학습한 모델(batch_first 수정 적용)로 불러옵니다.
- TTA(기본 4): 입력을 0/25/50/75 표본 앞으로 민 4가지(8이면 부호 반전까지 8가지)를 한 배치로 추론하고 되돌려 평균.
  검증 PESQ-WB: TTA 1 = 3.0629, 4 = 3.0792, 8 = 3.0805.
"""
import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
MPSENET_DIR = HERE / "third_party" / "MP-SENet"
SR = 16000

# MP-SENet 모델 파일은 학습용 패키지(pesq, joblib, matplotlib)를 모듈 맨 위에서 import한다.
# 추론에는 필요 없으므로, 설치되어 있지 않으면 빈 모듈로 대체해 추가 설치·다운로드 없이 동작하게 한다.
for _name, _attrs in {"pesq": ["pesq"], "joblib": ["Parallel", "delayed"]}.items():
    if importlib.util.find_spec(_name) is None:
        _m = types.ModuleType(_name)
        for _a in _attrs:
            setattr(_m, _a, None)
        sys.modules[_name] = _m
if importlib.util.find_spec("matplotlib") is None:
    for _name in ("matplotlib", "matplotlib.pylab"):
        sys.modules[_name] = types.ModuleType(_name)
    sys.modules["matplotlib"].use = lambda *a, **k: None
sys.path.insert(0, str(MPSENET_DIR))
from env import AttrDict  # noqa: E402
from models.model import MPNet  # noqa: E402


def mag_pha_stft(y, h):
    window = torch.hann_window(h.win_size, device=y.device)
    spec = torch.view_as_real(torch.stft(y, h.n_fft, hop_length=h.hop_size, win_length=h.win_size, window=window,
                                         center=True, pad_mode="reflect", normalized=False, return_complex=True))
    mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    return torch.pow(mag, h.compress_factor), pha


def mag_pha_istft(mag, pha, h):
    mag = torch.pow(mag, 1.0 / h.compress_factor)
    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    window = torch.hann_window(h.win_size, device=com.device)
    return torch.istft(com, h.n_fft, hop_length=h.hop_size, win_length=h.win_size, window=window, center=True)


def load_model(weights, config, device):
    h = AttrDict(json.loads(Path(config).read_text(encoding="utf-8")))
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = MPNet(h)
    if ckpt.get("batch_first", False):          # 처음부터 학습한 모델: Transformer/GRU를 [batch, seq, ch]로
        for m in model.modules():
            if isinstance(m, (torch.nn.MultiheadAttention, torch.nn.GRU)):
                m.batch_first = True
    model.load_state_dict(ckpt["generator"])
    model.batch_first = bool(ckpt.get("batch_first", False))
    return model.to(device).eval(), h


TTA_SETS = {1: [(0, 1)],
            4: [(0, 1), (25, 1), (50, 1), (75, 1)],
            8: [(sh, g) for sh in (0, 25, 50, 75) for g in (1, -1)]}


@torch.no_grad()
def enhance(model, h, wav, device, tta=4):
    """wav: float np [T] (16 kHz) → float np [T].
    TTA 변형(시간 이동 sh 표본, 부호 g)을 같은 길이 T+75로 맞춰 한 배치로 추론하고, 되돌린 뒤 평균한다."""
    combos = TTA_SETS[tta]
    T = len(wav)
    pad = max(sh for sh, _ in combos)
    x = torch.from_numpy(wav.astype(np.float32)).to(device)
    xb = torch.stack([g * torch.nn.functional.pad(x, (sh, pad - sh)) for sh, g in combos])  # [B, T+pad]
    if not getattr(model, "batch_first", False) and len(combos) > 1:   # 사전학습 원본 구조는 batch 1만 안전
        return np.mean([enhance(model, h, (g * np.pad(wav, (sh, 0))).astype(np.float32), device, 1)[sh:] * g
                        for sh, g in combos], axis=0)
    norm = torch.sqrt(xb.shape[-1] / torch.clamp((xb ** 2).sum(-1, keepdim=True), min=1e-8))
    mag, pha = mag_pha_stft(xb * norm, h)
    mag_g, pha_g, _ = model(mag, pha)
    y = mag_pha_istft(mag_g, pha_g, h) / norm
    y = torch.nn.functional.pad(y, (0, max(0, xb.shape[-1] - y.shape[-1])))[..., :xb.shape[-1]]
    out = torch.stack([g * y[k, sh:sh + T] for k, (sh, g) in enumerate(combos)]).mean(0)
    return out.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="input")
    ap.add_argument("--output", default="output")
    ap.add_argument("--weights", default=str(HERE / "weights" / "e32_g_best"))
    ap.add_argument("--config", default=str(MPSENET_DIR / "config.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tta", type=int, default=4, choices=sorted(TTA_SETS),
                    help="TTA 변형 수: 4(기본) / 8(점수 +0.001, 2배 느림) / 1(가장 빠름)")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, h = load_model(args.weights, args.config, device)
    inp, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in inp.iterdir() if p.suffix.lower() == ".wav")
    print(f"{len(files)} files | device {device} | tta {args.tta} | weights {args.weights}", flush=True)

    t0 = time.time()
    for k, path in enumerate(files, 1):
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        x = wav.mean(axis=1)                                   # 모노로 (입력은 원래 모노)
        if sr != SR:                                          # 규칙상 입력은 16 kHz지만 방어적으로 16 kHz로 변환
            x = resample_poly(x, SR, sr).astype(np.float32)
        y = enhance(model, h, x, device, args.tta)                       # 출력 길이 = 입력 길이 (16 kHz 기준)
        assert len(y) == len(x)
        sf.write(out / path.name, np.clip(y, -1.0, 1.0), SR, subtype="PCM_16")
        if k % 50 == 0 or k == len(files):
            print(f"  {k}/{len(files)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"done: {len(files)} files → {out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
