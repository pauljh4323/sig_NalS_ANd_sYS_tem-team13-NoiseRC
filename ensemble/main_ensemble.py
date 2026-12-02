"""앙상블 추론: input/의 모든 WAV → output/에 같은 파일명, 16 kHz 모노 PCM16, 입력과 같은 표본 수.

    python ensemble/main_ensemble.py [--input input] [--output output] [--tta 1|4|8] [--device cpu|cuda]

두 모델을 합친다.
  A) MP-SENet (사전학습 DNS에서 미세조정한 ft02 epoch 32, ensemble/weights/e32_g_best)  + TTA 4
  B) 팀원 BiGRU 마스크 (weights/gru_v8p2zw80.pt, configs/submission.yaml 그대로)
합치는 방식: B의 출력을 A 출력의 RMS에 맞춘 뒤, STFT(512/256, hann) 크기를 기하평균 sqrt(|A|·|B|)로 결합하고 위상은 A를 쓴다.
한쪽 모델이 실패하면 다른 쪽 출력만, 둘 다 실패하면 입력을 그대로 복사한다(배치는 중단하지 않음).
네트워크 접근·다운로드 없음. 팀원 파일(main.py, src/, weights/, configs/)은 수정하지 않았다.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from math import gcd
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

import mpsenet_infer as mp  # noqa: E402  (우리 MP-SENet 추론 코드)
from nrc.methods import get_method  # noqa: E402  (팀원 BiGRU 추론 코드)

SR = 16000
N_FFT, HOP = 512, 256
MIN_LEN = N_FFT  # 이보다 짧으면 STFT 결합을 건너뛰고 MP-SENet 출력만 사용
# 아주 작은 입력(피크 0.2 미만)만 피크 0.95로 키워서 추론한다. 측정: 감쇠 -30~-50 dB 입력에서 앙상블 PESQ가
# 2.78~1.42 -> 3.08~3.01로 회복. 평가셋 5개의 정상 레벨 입력(피크 최소 0.28)은 한 개도 바뀌지 않는다.
# 출력은 키운 크기 그대로 저장한다(PESQ는 레벨에 영향받지 않고, 작은 크기로 되돌리면 16비트 양자화 잡음이 생긴다).
QUIET_PEAK, TARGET_PEAK, MIN_PEAK = 0.2, 0.95, 1e-4  # 거의 무음(피크 1e-4 이하)이면 잡음만 키우게 되므로 건드리지 않음


def load_team(config: Path):
    cfg = yaml.safe_load(open(config, encoding="utf-8")) or {}
    return get_method(cfg["method"], **(cfg.get("params") or {}))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12)


def geo_combine(e: np.ndarray, t: np.ndarray) -> np.ndarray:
    """e: 기준(위상 제공) 출력, t: 같은 길이·레벨의 다른 출력. 크기 스펙트럼의 기하평균."""
    win = torch.hann_window(N_FFT)
    E = torch.stft(torch.from_numpy(e.astype(np.float32)), N_FFT, HOP, window=win, return_complex=True)
    T = torch.stft(torch.from_numpy(t.astype(np.float32)), N_FFT, HOP, window=win, return_complex=True)
    mag = torch.sqrt(E.abs() * T.abs())
    return torch.istft(torch.polar(mag, torch.angle(E)), N_FFT, HOP, window=win, length=len(e)).numpy()


def normalize_quiet(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """피크가 MIN_PEAK~QUIET_PEAK 사이인 작은 입력만 피크 TARGET_PEAK 로 키운다. (입력, 키웠는지)."""
    peak = float(np.abs(x).max()) if x.size else 0.0
    if MIN_PEAK < peak < QUIET_PEAK:
        return (x * np.float32(TARGET_PEAK / peak)).astype(np.float32), True
    return x, False


def fit_length(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if y.size >= n else np.pad(y, (0, n - y.size))


def enhance(x: np.ndarray, mp_model, mp_h, team, device, tta: int):
    """x: float32 [T] 16 kHz → (출력, 사용한 모델 설명)."""
    e = t = None
    try:
        e = fit_length(mp.enhance(mp_model, mp_h, x, device, tta), len(x)).astype(np.float64)
    except Exception as exc:  # noqa: BLE001
        print(f"  MP-SENet 실패: {type(exc).__name__}: {exc}", file=sys.stderr)
    try:
        t = fit_length(np.asarray(team(x.astype(np.float64), SR), dtype=np.float64), len(x))
    except Exception as exc:  # noqa: BLE001
        print(f"  BiGRU 실패: {type(exc).__name__}: {exc}", file=sys.stderr)
    ok = lambda y: y is not None and np.isfinite(y).all()  # noqa: E731
    if ok(e) and ok(t) and len(x) >= MIN_LEN:
        t = t * rms(e) / rms(t)                                   # 팀원 출력은 고정 레벨이라 먼저 맞춤
        y = geo_combine(e, t)
        if np.isfinite(y).all():
            return y, "ensemble"
    if ok(e):
        return e, "mpsenet-only"
    if ok(t):
        return t * (rms(x) / rms(t)), "bigru-only"
    return None, "failed"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="input")
    ap.add_argument("--output", default="output")
    ap.add_argument("--weights", default=str(HERE / "weights" / "e32_g_best"))
    ap.add_argument("--team_config", default=str(REPO / "configs" / "submission.yaml"))
    ap.add_argument("--tta", type=int, default=None, choices=sorted(mp.TTA_SETS),
                    help="시간 이동 TTA 횟수. 기본: GPU 4, CPU 1 (CPU 4회는 파일당 약 50 s로 느림)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.tta is None:
        a.tta = 4 if a.device.startswith("cuda") else 1

    in_dir, out_dir = Path(a.input).resolve(), Path(a.output).resolve()
    if not in_dir.is_dir():
        print(f"error: input directory not found: {in_dir}", file=sys.stderr)
        return 1
    device = torch.device(a.device)
    mp_model, mp_h = mp.load_model(a.weights, mp.MPSENET_DIR / "config.json", device)
    team = load_team(Path(a.team_config))
    files = sorted(p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    print(f"{len(files)} files | device {device} | tta {a.tta}", flush=True)

    t0, modes = time.time(), {}
    for k, src in enumerate(files, 1):
        dst = out_dir / src.relative_to(in_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            wav, sr = sf.read(str(src), dtype="float32", always_2d=True)
            x = wav.mean(axis=1)
            if sr != SR:
                g = gcd(SR, sr)
                x = resample_poly(x, SR // g, sr // g).astype(np.float32)
            x_in, boosted = normalize_quiet(x)
            y, mode = enhance(x_in, mp_model, mp_h, team, device, a.tta)
            mode = mode + "+boost" if boosted else mode
            if y is None:
                raise ValueError("both models failed")
            sf.write(str(dst), np.clip(fit_length(y, len(x)), -1.0, 1.0), SR, subtype="PCM_16")
        except Exception as exc:  # noqa: BLE001  (배치 중단 방지: 입력을 그대로 복사)
            mode = "copied-input"
            print(f"FAILED {src.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            shutil.copyfile(src, dst)
        modes[mode] = modes.get(mode, 0) + 1
        if k % 50 == 0 or k == len(files):
            print(f"  {k}/{len(files)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"done: {len(files)} files -> {out_dir} ({time.time() - t0:.1f}s) modes={modes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
