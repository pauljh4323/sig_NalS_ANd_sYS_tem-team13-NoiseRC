"""MP-SENet 미세조정 (챌린지 Train셋으로 학습, Validation셋은 가중치 선택에만 사용).

규칙 준수:
  - 학습 입력/목표: Train셋의 noisy/clean 쌍, 그리고 Train셋 잡음(noisy - clean)으로 재합성한 쌍만 사용
  - Validation셋: 매 epoch 평균 PESQ-WB로 최고 가중치를 선택할 때만 사용 (학습에 사용하지 않음)
  - 초기값: MP-SENet 공개 DNS 사전학습 가중치 (third_party/MP-SENet, MIT License)

손실 함수는 MP-SENet 원본 train.py와 동일:
  0.9*Magnitude + 0.3*Phase(IP+GD+IAF) + 0.1*Complex + 0.1*Consistency + 0.2*Time + 0.05*Metric(GAN)

사용 예:
  python train_mpsenet_ft.py --data_dir /content/data --out_dir /content/drive/.../runs/ft01
  (같은 out_dir로 다시 실행하면 last.pt에서 이어서 학습)
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from pesq import pesq
from scipy.signal import fftconvolve, resample_poly

HERE = Path(__file__).resolve().parent
MPSENET_DIR = HERE / "third_party" / "MP-SENet"
sys.path.insert(0, str(MPSENET_DIR))
from env import AttrDict  # noqa: E402
from models.discriminator import MetricDiscriminator  # noqa: E402
from models.model import MPNet, phase_losses  # noqa: E402

SR = 16000


# ----------------------------------------------------------------------------- STFT (MP-SENet dataset.py와 동일)
def mag_pha_stft(y, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    window = torch.hann_window(win_size, device=y.device)
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=window, center=center,
                      pad_mode="reflect", normalized=False, return_complex=True)
    spec = torch.view_as_real(spec)
    mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    mag = torch.pow(mag, compress_factor)
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com


def mag_pha_istft(mag, pha, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    mag = torch.pow(mag, 1.0 / compress_factor)
    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    window = torch.hann_window(win_size, device=com.device)
    return torch.istft(com, n_fft, hop_length=hop_size, win_length=win_size, window=window, center=center)


# ----------------------------------------------------------------------------- 데이터
def load_split(data_dir, split):
    wav = np.load(Path(data_dir) / f"{split}_int16.npy").astype(np.float32) / 32768.0  # [N, (noisy, clean), T]
    manifest = pd.read_csv(Path(data_dir) / f"{split}_samples.csv")
    assert len(manifest) == len(wav)
    return wav[:, 0].copy(), wav[:, 1].copy(), manifest


SPEED_RATIOS = [(10, 9), (20, 19), (20, 21), (10, 11)]        # resample_poly(up, down): 약 0.9~1.1배 속도/피치 변화


def load_ext_noise(npy):
    """prep_ext_data.py가 만든 noise_pool_int16.npy를 파일 단위 배열 목록으로 되돌린다 (index csv는 같은 폴더)."""
    if not npy:
        return []
    pool = np.load(npy, mmap_mode="r")
    idx = pd.read_csv(Path(npy).with_name("noise_pool_index.csv"))
    out = [np.asarray(pool[r.start:r.start + r.length], dtype=np.float32) / 32768 for r in idx.itertuples()]
    print(f"외부 잡음 {len(out)}개 파일 로드 ({idx.length.sum() / SR / 3600:.1f} h): {idx.source.value_counts().to_dict()}", flush=True)
    return out


def load_ext_speech(npy):
    return np.load(npy).astype(np.float32) / 32768 if npy else None


def load_hu_noise(wav_dir):
    """--hu_dir: 16 kHz 모노 wav 폴더(Hu 비음성 잡음 중 학습용 A 목록). 파일 단위 float32 배열 목록."""
    if not wav_dir:
        return []
    import soundfile as sf
    files = sorted(Path(wav_dir).glob("*.wav"))
    out = []
    for f in files:
        x, sr = sf.read(str(f), dtype="float32", always_2d=True)
        assert sr == SR, f"{f.name}: {sr} Hz"
        out.append(x.mean(1))
    print(f"Hu 잡음 {len(out)}개 파일 로드: {[f.stem for f in files]}", flush=True)
    return out


class RemixDataset(torch.utils.data.Dataset):
    """Train셋으로 학습 쌍을 무한히 만들어 내는 데이터셋. 외부 잡음(--ext_noise)·외부 음성(--ext_speech)·합성 웅성거림(--p_babble)은 선택 사항.

    - p_orig 비율: Train 원본 noisy/clean 쌍 그대로
    - 나머지: Train clean i (+ 확률 p_speed로 0.9~1.1배 속도/피치 변환 → 가상 화자)
              + Train 잡음 j (noisy-clean, 무작위 순환 이동, 확률 p_noise_mix로 다른 잡음과 2중 혼합)
              을 SNR {snr_choices}±jitter dB로 혼합. SNR은 잘라낸 구간 기준.
    """

    def __init__(self, noisy, clean, manifest, segment, epoch_size, p_orig, snr_choices, snr_jitter, seed,
                 p_speed=0.0, p_noise_mix=0.0, ext_noise=(), p_ext=0.0, p_babble=0.0, ext_speech=None, p_ext_speech=0.0,
                 p_synth=0.0, p_shape=0.0, hu_noise=(), p_hu=0.0):
        self.p_synth, self.p_shape = p_synth, p_shape
        self.hu_noise, self.p_hu = list(hu_noise), (p_hu if hu_noise else 0.0)
        self.noisy, self.clean = noisy, clean
        self.ext_noise, self.p_ext, self.p_babble = list(ext_noise), (p_ext if ext_noise else 0.0), p_babble
        self.ext_speech, self.p_ext_speech = ext_speech, (p_ext_speech if ext_speech is not None else 0.0)
        self.noise = noisy - clean                                   # 혼합이 가산적임을 데이터 분석으로 확인
        counts = manifest.noise_category.map(manifest.noise_category.value_counts()).to_numpy(float)
        w = 1.0 / np.sqrt(counts)                                    # 희귀 잡음 카테고리를 더 자주 선택
        self.noise_p = w / w.sum()
        self.segment, self.epoch_size = segment, epoch_size
        self.p_orig, self.snr_choices, self.snr_jitter = p_orig, np.asarray(snr_choices, float), snr_jitter
        self.p_speed, self.p_noise_mix = p_speed, p_noise_mix
        self.rng = np.random.default_rng(seed)
        self.n = len(clean)

    def __len__(self):
        return self.epoch_size

    def _noise_segment(self, rng):
        j = int(rng.choice(self.n, p=self.noise_p))
        z = np.roll(self.noise[j], int(rng.integers(self.noise.shape[1])))
        start = int(rng.integers(0, len(z) - self.segment + 1))
        return z[start:start + self.segment].astype(np.float64)

    def _ext_segment(self, rng):
        z = self.ext_noise[int(rng.integers(len(self.ext_noise)))]
        if len(z) < self.segment:                                    # 짧은 클립(ESC-50 등)은 반복해서 이어 붙임
            z = np.tile(z, -(-self.segment // len(z)))
        start = int(rng.integers(0, len(z) - self.segment + 1))
        return z[start:start + self.segment].astype(np.float64)

    def _babble_segment(self, rng, i):
        """학습용 clean 음성 3~8개를 겹쳐 만든 합성 웅성거림 (대상 화자 i 자신은 제외)."""
        k, z = int(rng.integers(3, 9)), 0.0
        for j in rng.choice([x for x in range(self.n) if x != i], k, replace=False):
            u = self.clean[j].astype(np.float64)
            start = int(rng.integers(0, len(u) - self.segment + 1))
            seg = u[start:start + self.segment]
            z = z + seg / max(np.sqrt(np.mean(seg ** 2)), 1e-6)
        return z

    def _synth_segment(self, rng):
        """코퍼스에 없는 소리까지 대비하는 합성 잡음: 유색(1/f^b), 대역 제한, 험(전원 주파수 계열), 충격음. 40%는 진폭 변조."""
        n, t = self.segment, np.arange(self.segment) / SR
        w, f = rng.standard_normal(n), np.fft.rfftfreq(self.segment, 1 / SR)
        kind = int(rng.integers(4))
        if kind == 0:
            z = np.fft.irfft(np.fft.rfft(w) / np.maximum(f, 50) ** (rng.uniform(0, 2.2) / 2), n)   # 50 Hz 미만은 평탄: 들리지 않는 초저주파가 전력을 지배하지 않게
        elif kind == 1:
            lo = rng.uniform(50, 3000)
            hi = min(lo * rng.uniform(1.5, 6), 7800)
            F = np.fft.rfft(w)
            F[(f < lo) | (f > hi)] = 0
            z = np.fft.irfft(F, n)
        elif kind == 2:
            f0 = float(rng.choice([50, 60, 100, 120, rng.uniform(80, 400)]))
            z = 0.05 * w + sum(rng.uniform(0.2, 1) / h * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.28))
                               for h in range(1, int(rng.integers(2, 9))) if f0 * h < 7800)
        else:
            z = np.zeros(n)
            k = int(rng.integers(5, 200))
            z[rng.integers(0, n, k)] = rng.standard_normal(k) * rng.uniform(0.5, 3)
            tau = rng.uniform(0.0005, 0.02) * SR
            z = fftconvolve(z, np.exp(-np.arange(int(5 * tau)) / tau))[:n] + 0.02 * w
        if rng.random() < 0.4:
            z = z * (1 + 0.8 * np.sin(2 * np.pi * rng.uniform(0.2, 8) * t + rng.uniform(0, 6.28)))
        return z

    def _shape(self, rng, z):
        """잡음에만 적용(음성은 그대로 두어 학습 목표 유지): 잔향(RT60 0.15~1.0 s)과 무작위 스펙트럼 기울기."""
        if rng.random() < 0.5:
            L = int(rng.uniform(0.15, 1.0) * SR)
            z = fftconvolve(z, rng.standard_normal(L) * np.exp(-6.9 * np.arange(L) / L))[:len(z)]
        if rng.random() < 0.5:
            f = np.maximum(np.fft.rfftfreq(len(z), 1 / SR), 50)
            z = np.fft.irfft(np.fft.rfft(z) * (f / 1000) ** (-rng.uniform(-0.8, 0.8)), len(z))
        return z

    def _hu_segment(self, rng):
        z = self.hu_noise[int(rng.integers(len(self.hu_noise)))]
        if len(z) < self.segment:
            z = np.tile(z, -(-self.segment // len(z)))
        z = np.roll(z, int(rng.integers(len(z))))                    # 무작위 순환 이동 (긴 파일도 위치가 다양하게)
        return z[:self.segment].astype(np.float64)

    def _pick_noise(self, rng, i):
        if self.p_hu and rng.random() < self.p_hu:                   # Hu A 잡음: 나머지 확률은 아래 기존 비율대로
            return self._hu_segment(rng)
        r = rng.random()
        if r < self.p_babble:
            return self._babble_segment(rng, i)
        if r < self.p_babble + self.p_ext:
            z = self._ext_segment(rng)
        elif r < self.p_babble + self.p_ext + self.p_synth:
            z = self._synth_segment(rng)
        else:
            z = self._noise_segment(rng)
        return self._shape(rng, z) if rng.random() < self.p_shape else z

    def __getitem__(self, idx):
        rng, seg = self.rng, self.segment
        i = int(rng.integers(self.n))
        if rng.random() < self.p_orig:
            start = int(rng.integers(0, self.clean.shape[1] - seg + 1))
            c = self.clean[i, start:start + seg].astype(np.float64)
            y = self.noisy[i, start:start + seg].astype(np.float64)
        else:
            src = self.ext_speech[int(rng.integers(len(self.ext_speech)))] if rng.random() < self.p_ext_speech else self.clean[i]
            if rng.random() < self.p_speed:
                up, down = SPEED_RATIOS[int(rng.integers(len(SPEED_RATIOS)))]
                src = resample_poly(src, up, down)
            start = int(rng.integers(0, len(src) - seg + 1))
            c = src[start:start + seg].astype(np.float64)
            z = self._pick_noise(rng, i)
            if rng.random() < self.p_noise_mix:                      # 두 잡음을 -5~+5 dB 비율로 섞음
                z2 = self._pick_noise(rng, i)
                rel = 10 ** (rng.uniform(-5, 5) / 20)
                z = z + rel * z2 * np.sqrt(np.mean(z ** 2) / max(np.mean(z2 ** 2), 1e-12))
            snr = rng.choice(self.snr_choices) + rng.uniform(-self.snr_jitter, self.snr_jitter)
            c_pow = max(np.mean(c ** 2), 1e-10)
            scale = np.sqrt(c_pow / (max(np.mean(z ** 2), 1e-12) * 10 ** (snr / 10)))
            y = c + scale * z
        norm = np.sqrt(len(y) / max(float(np.sum(y ** 2)), 1e-8))  # MP-SENet 입력 정규화
        return torch.from_numpy((c * norm).astype(np.float32)), torch.from_numpy((y * norm).astype(np.float32))


# ----------------------------------------------------------------------------- 평가
def write_progress(path, **info):
    """진행 상황(progress.json)을 원자적으로 기록. progress.py가 읽어 막대로 보여 준다."""
    try:
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps({**info, "updated": time.time()}))
        os.replace(tmp, path)
    except OSError:                                                   # Drive 동기화 충돌로 학습이 죽으면 안 됨 (진행 표시는 부가 기능)
        pass


def _pesq_wb(ref, deg):
    try:
        return float(pesq(SR, ref, deg, "wb"))
    except Exception:
        return float("nan")


def apply_batch_first(model):
    """처음부터 학습할 때 사용: MP-SENet README가 권장하는 batch_first=True 수정.
    MultiheadAttention/GRU가 [batch, seq, ch]로 동작해 Transformer가 의도대로 시간/주파수축을 보게 되고
    배치 처리가 가능해진다. (사전학습 가중치는 이 수정 없이 학습되었으므로 미세조정에는 쓰지 않는다)"""
    for m in model.modules():
        if isinstance(m, (torch.nn.MultiheadAttention, torch.nn.GRU)):
            m.batch_first = True
    return model


def build_generator(h, batch_first, device):
    gen = MPNet(h)
    if batch_first:
        apply_batch_first(gen)
    return gen.to(device)


def gen_forward(gen, n_mag, n_pha):
    """샘플별(배치 1) forward 후 결합.
    MP-SENet의 Transformer/GRU는 batch_first 없이 작성되어 배치 크기 >1이면 샘플들이 한 시퀀스로 이어져
    (메모리 폭증 + 샘플 간 정보 섞임) 추론(배치 1)과 동작이 달라진다. 사전학습 가중치가 이 구조로 학습되었으므로
    구조는 그대로 두고, 학습·추론 모두 배치 1 동작으로 통일한다."""
    outs = [gen(n_mag[k:k + 1], n_pha[k:k + 1]) for k in range(n_mag.shape[0])]
    return tuple(torch.cat(parts, 0) for parts in zip(*outs))


@torch.inference_mode()
def enhance(model, noisy, h, device, batch=1):
    """noisy: np [N, T] → np [N, T]. 추론과 동일한 처리 (입력 정규화 → STFT → 모델 → iSTFT → 역정규화).
    batch는 반드시 1 (gen_forward 설명 참고)."""
    assert batch == 1 or getattr(model, "batch_first", False)
    model.eval()
    outs = []
    for s in range(0, len(noisy), batch):
        x = torch.from_numpy(noisy[s:s + batch]).to(device)
        norm = torch.sqrt(x.shape[-1] / torch.clamp((x ** 2).sum(-1, keepdim=True), min=1e-8))
        mag, pha, _ = mag_pha_stft(x * norm, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
        amp_g, pha_g, _ = model(mag, pha)
        y = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor) / norm
        y = F.pad(y, (0, max(0, x.shape[-1] - y.shape[-1])))[..., :x.shape[-1]]
        outs.append(y.float().cpu().numpy())
    return np.concatenate(outs)


def validate(model, val_noisy, val_clean, h, device, n_jobs):
    est = enhance(model, val_noisy, h, device, batch=4 if getattr(model, "batch_first", False) else 1)
    scores = np.array(Parallel(n_jobs=n_jobs)(delayed(_pesq_wb)(c, e) for c, e in zip(val_clean, est)))
    return float(np.nanmean(scores)), scores


def batch_pesq_norm(clean, gen, n_jobs):
    scores = Parallel(n_jobs=n_jobs)(delayed(_pesq_wb)(c, g) for c, g in zip(clean, gen))
    scores = np.array(scores)
    if np.isnan(scores).any():
        return None
    return torch.tensor((scores - 1) / 3.5, dtype=torch.float32)   # MP-SENet과 같은 [0,1] 정규화


# ----------------------------------------------------------------------------- 학습
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--init", default=str(MPSENET_DIR / "best_ckpt" / "g_best_dns"),
                    help="초기 가중치 경로. 'none'이면 무작위 초기화(처음부터 학습)")
    ap.add_argument("--batch_first", action="store_true",
                    help="MP-SENet batch_first 수정 적용 (처음부터 학습 전용, 배치 처리로 고속)")
    ap.add_argument("--config", default=str(MPSENET_DIR / "best_ckpt" / "config.json"))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--epoch_size", type=int, default=1296, help="epoch당 학습 샘플 수 (재합성 포함)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--segment", type=int, default=32000, help="학습 구간 길이(표본). 원본 MP-SENet 설정 2초")
    ap.add_argument("--lr_g", type=float, default=5e-5)
    ap.add_argument("--lr_d", type=float, default=2e-4)
    ap.add_argument("--lr_decay", type=float, default=0.97, help="epoch마다 곱하는 학습률 감쇠")
    ap.add_argument("--p_orig", type=float, default=0.3, help="원본 쌍 그대로 쓰는 비율")
    ap.add_argument("--snr_choices", type=float, nargs="+", default=[0, 5, 10, 15])
    ap.add_argument("--snr_jitter", type=float, default=2.5)
    ap.add_argument("--metric_weight", type=float, default=0.05)
    ap.add_argument("--metric_start_epoch", type=int, default=2, help="이 epoch부터 생성기에 metric loss 적용 (판별기 예열)")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--grad_clip", type=float, default=10.0)
    ap.add_argument("--patience", type=int, default=6, help="최고 PESQ 갱신이 없을 때 조기 종료까지 epoch 수")
    ap.add_argument("--min_delta", type=float, default=0.002)
    ap.add_argument("--max_hours", type=float, default=10.0)
    ap.add_argument("--val_limit", type=int, default=0, help="디버그용: 검증 파일 수 제한 (0=전체)")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="생성기 forward를 bf16 autocast로 (STFT·손실은 fp32)")
    ap.add_argument("--amp_dtype", choices=["bf16", "fp16"], default="bf16",
                    help="--amp 정밀도. T4처럼 bf16 미지원 GPU는 fp16 (GradScaler 사용)")
    ap.add_argument("--micro_batch", type=int, default=4, help="batch_first 모드에서 한 번에 forward할 샘플 수 (메모리)")
    ap.add_argument("--p_speed", type=float, default=0.0, help="재합성 clean에 0.9~1.1배 속도/피치 변환 확률")
    ap.add_argument("--p_noise_mix", type=float, default=0.0, help="재합성 시 두 Train 잡음을 섞을 확률")
    ap.add_argument("--ext_noise", default="", help="외부 잡음 풀 noise_pool_int16.npy (prep_ext_data.py 결과). 비우면 사용 안 함")
    ap.add_argument("--ext_speech", default="", help="외부 깨끗한 음성 speech_ext_int16.npy (prep_ext_data.py 결과)")
    ap.add_argument("--p_ext_speech", type=float, default=0.0, help="재합성 clean을 외부 음성에서 뽑을 확률")
    ap.add_argument("--p_ext", type=float, default=0.0, help="재합성 잡음을 외부 잡음 풀에서 뽑을 확률")
    ap.add_argument("--p_babble", type=float, default=0.0, help="재합성 잡음을 학습용 clean 음성을 겹친 합성 웅성거림으로 만들 확률")
    ap.add_argument("--p_synth", type=float, default=0.0, help="재합성 잡음을 합성 잡음(유색·대역제한·험·충격음)으로 만들 확률")
    ap.add_argument("--p_shape", type=float, default=0.0, help="재합성 잡음에 잔향·스펙트럼 기울기를 적용할 확률 (babble 제외)")
    ap.add_argument("--val_every", type=int, default=1, help="N epoch마다 검증 (마지막 epoch는 항상 검증)")
    ap.add_argument("--val_ema_only", action="store_true", help="검증에서 raw 가중치는 건너뛰고 EMA만 평가")
    ap.add_argument("--compile", action="store_true", help="학습용 생성기 forward에 torch.compile 사용 (검증·저장은 원본 모듈)")
    ap.add_argument("--compile_mode", default="default", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"])
    ap.add_argument("--lr_reset", type=float, default=0.0,
                    help=">0이면 재개 시 한 번만 학습률을 이 값으로 되돌리고 --lr_decay로 새로 감쇠 (last.pt의 gamma 무시)")
    ap.add_argument("--pesq_loss_weight", type=float, default=0.0,
                    help=">0이면 미분 가능한 PESQ 근사 손실(torch-pesq, 학습 전용 패키지)을 이 비중으로 추가")
    ap.add_argument("--snapshot_every", type=int, default=0, help=">0이면 N epoch마다 EMA 가중치를 snapshots/에 저장 (앙상블용)")
    ap.add_argument("--hu_dir", default="", help="Hu 비음성 잡음(학습용 A 목록) 16 kHz wav 폴더. 비우면 사용 안 함")
    ap.add_argument("--p_hu", type=float, default=0.0, help="재합성 잡음을 Hu 폴더에서 뽑을 확률 (나머지는 기존 --p_ext 등 비율)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True   # L4/A100: TF32로 행렬곱·합성곱 가속
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_jobs = os.cpu_count() or 2
    h = AttrDict(json.loads(Path(args.config).read_text()))

    tr_noisy, tr_clean, tr_manifest = load_split(args.data_dir, "train")
    va_noisy, va_clean, va_manifest = load_split(args.data_dir, "validation")
    if args.val_limit:
        va_noisy, va_clean = va_noisy[:args.val_limit], va_clean[:args.val_limit]
    assert not set(tr_manifest.segment_id) & set(va_manifest.segment_id)

    dataset = RemixDataset(tr_noisy, tr_clean, tr_manifest, args.segment, args.epoch_size, args.p_orig,
                           args.snr_choices, args.snr_jitter, args.seed, args.p_speed, args.p_noise_mix,
                           load_ext_noise(args.ext_noise), args.p_ext, args.p_babble, load_ext_speech(args.ext_speech), args.p_ext_speech,
                           args.p_synth, args.p_shape, load_hu_noise(args.hu_dir), args.p_hu)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=True,
                                         num_workers=args.num_workers, pin_memory=True)

    if args.batch_first and args.init != "none":
        raise SystemExit("--batch_first는 사전학습 가중치와 호환되지 않습니다 (--init none 과 함께 사용)")
    gen = build_generator(h, args.batch_first, device)
    gen.batch_first = args.batch_first
    if args.init != "none":
        gen.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["generator"])
    disc = MetricDiscriminator().to(device)
    pesq_fn = None
    if args.pesq_loss_weight > 0:
        from torch_pesq import PesqLoss                          # 학습에만 필요 (추론 코드는 사용 안 함)
        pesq_fn = PesqLoss(0.5, sample_rate=SR).to(device)
    ema = copy.deepcopy(gen).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt_g = torch.optim.AdamW(gen.parameters(), args.lr_g, betas=[h.adam_b1, h.adam_b2])
    opt_d = torch.optim.AdamW(disc.parameters(), args.lr_d, betas=[h.adam_b1, h.adam_b2])
    sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=args.lr_decay)
    sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=args.lr_decay)
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.amp_dtype == "fp16")

    lr_reset_epoch = None
    history, start_epoch, best = [], 1, {"pesq": -1.0, "epoch": None, "which": None}
    last_path = out / "last.pt"
    if last_path.is_file():                                          # 이어서 학습
        ck = torch.load(last_path, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"]); disc.load_state_dict(ck["disc"]); ema.load_state_dict(ck["ema"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        sch_g.load_state_dict(ck["sch_g"]); sch_d.load_state_dict(ck["sch_d"])
        history, best, start_epoch = ck["history"], ck["best"], ck["epoch"] + 1
        dataset.rng = np.random.default_rng(args.seed + start_epoch)
        lr_reset_epoch = ck.get("lr_reset_epoch")
        if args.lr_reset > 0 and lr_reset_epoch is None:
            for opt in (opt_g, opt_d):
                for group in opt.param_groups:
                    group["lr"] = group["initial_lr"] = args.lr_reset
            # ExponentialLR.state_dict()에 gamma가 들어 있으므로 스케줄러를 새로 만들어야 새 감쇠율이 적용됨
            sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=args.lr_decay)
            sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=args.lr_decay)
            lr_reset_epoch = start_epoch
            (out / f"args_from_epoch{start_epoch}.json").write_text(json.dumps(vars(args), indent=1))
        print(f"lr {opt_g.param_groups[0]['lr']:.2e} | gamma {sch_g.gamma} | lr_reset_epoch {lr_reset_epoch}", flush=True)
        print(f"resume from epoch {ck['epoch']} | best {best}", flush=True)
    else:
        (out / "args.json").write_text(json.dumps(vars(args), indent=1))
        t0 = time.time()
        p0, _ = validate(gen, va_noisy, va_clean, h, device, n_jobs)
        print(f"epoch 0 (초기 가중치) val PESQ-WB {p0:.4f} ({time.time() - t0:.0f}s)", flush=True)
        history.append({"epoch": 0, "val_pesq_raw": p0, "val_pesq_ema": p0})
        best = {"pesq": p0, "epoch": 0, "which": "init"}
        torch.save({"generator": gen.state_dict(), "batch_first": args.batch_first}, out / "g_best")

    started, stale = time.time(), 0
    gen_fwd = torch.compile(gen, mode=args.compile_mode) if args.compile else gen
    for epoch in range(start_epoch, args.epochs + 1):
        gen.train(); disc.train()
        t0, sums, n_steps, n_pesq_skip = time.time(), {}, 0, 0
        total_steps, prog = len(loader), out / "progress.json"
        write_progress(prog, epoch=epoch, epochs=args.epochs, phase="train", step=0, total=total_steps, epoch_start=t0)
        use_metric = epoch >= args.metric_start_epoch and args.metric_weight > 0
        for clean, noisy in loader:
            clean, noisy = clean.to(device, non_blocking=True), noisy.to(device, non_blocking=True)
            B = clean.shape[0]
            c_mag, c_pha, c_com = mag_pha_stft(clean, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            n_mag, n_pha, _ = mag_pha_stft(noisy, h.n_fft, h.hop_size, h.win_size, h.compress_factor)

            # --- 생성기: 샘플별(배치 1) forward + 즉시 backward로 기울기 누적 (gen_forward 설명 참고)
            opt_g.zero_grad(set_to_none=True)
            audio_list, mag_gh_list, step_sums = [], [], {}
            micro = min(args.micro_batch, B) if args.batch_first else 1
            for k in range(0, B, micro):
                s = slice(k, k + micro)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=args.amp):
                    mag_g, pha_g, com_g = gen_fwd(n_mag[s], n_pha[s])
                mag_g, pha_g, com_g = mag_g.float(), pha_g.float(), com_g.float()
                audio_g = mag_pha_istft(mag_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                mag_gh, _, com_gh = mag_pha_stft(audio_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                loss_mag = F.mse_loss(c_mag[s], mag_g)
                ip, gd, iaf = phase_losses(c_pha[s], pha_g)
                loss_pha = ip + gd + iaf
                loss_com = F.mse_loss(c_com[s], com_g) * 2
                loss_stft = F.mse_loss(com_g, com_gh) * 2
                loss_time = F.l1_loss(clean[s], audio_g)
                loss_metric = (F.mse_loss(disc(c_mag[s], mag_gh).flatten(), torch.ones(mag_gh.shape[0], device=device))
                               if use_metric else torch.zeros((), device=device))
                loss_pesq = (pesq_fn(clean[s], audio_g).mean() if pesq_fn is not None
                             else torch.zeros((), device=device))
                loss_g = (0.9 * loss_mag + 0.3 * loss_pha + 0.1 * loss_com + 0.1 * loss_stft + 0.2 * loss_time
                          + args.metric_weight * loss_metric + args.pesq_loss_weight * loss_pesq)
                scaler.scale(loss_g * (micro / B)).backward()
                audio_list.append(audio_g.detach())
                mag_gh_list.append(mag_gh.detach())
                for name, v in {"g": loss_g, "mag": loss_mag, "pha": loss_pha, "com": loss_com, "stft": loss_stft,
                                "time": loss_time, "metric": loss_metric, "pesq": loss_pesq}.items():
                    step_sums[name] = step_sums.get(name, 0.0) + float(v.detach()) * micro / B
            scaler.unscale_(opt_g)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(gen.parameters(), args.grad_clip)
            scaler.step(opt_g)                                       # fp16에서 inf/nan 기울기면 이 step은 건너뜀
            scaler.update()
            with torch.no_grad():
                for pe, pg in zip(ema.parameters(), gen.parameters()):
                    pe.mul_(args.ema_decay).add_(pg.detach(), alpha=1 - args.ema_decay)
                for be, bg in zip(ema.buffers(), gen.buffers()):
                    be.copy_(bg)

            # --- 판별기: 실제 PESQ(정규화)를 예측하도록 학습 (판별기는 합성곱만 있어 배치 처리 가능)
            loss_d = torch.zeros((), device=device)
            if args.metric_weight > 0:
                audio_all, mag_gh_all = torch.cat(audio_list), torch.cat(mag_gh_list)
                score = batch_pesq_norm(list(clean.cpu().numpy()), list(audio_all.cpu().numpy()), n_jobs)
                opt_d.zero_grad(set_to_none=True)
                loss_d = F.mse_loss(disc(c_mag, c_mag).flatten(), torch.ones(B, device=device))
                if score is not None:
                    loss_d = loss_d + F.mse_loss(disc(c_mag, mag_gh_all).flatten(), score.to(device))
                else:
                    n_pesq_skip += 1
                loss_d.backward()
                opt_d.step()
            step_sums["d"] = float(loss_d.detach())
            for name, v in step_sums.items():
                sums[name] = sums.get(name, 0.0) + v
            n_steps += 1
            if n_steps % 4 == 0 or n_steps == total_steps:
                write_progress(prog, epoch=epoch, epochs=args.epochs, phase="train", step=n_steps, total=total_steps, epoch_start=t0)
        sch_g.step(); sch_d.step()
        train_sec = time.time() - t0

        if not all(np.isfinite(v) for v in sums.values()):         # 발산: 검증을 건너뛰는 epoch에서도 NaN이 저장되지 않게 함
            raise SystemExit(f"Error: epoch {epoch} 학습 손실이 NaN (가중치 발산) — 저장하지 않고 종료")
        t1 = time.time()
        write_progress(prog, epoch=epoch, epochs=args.epochs, phase="validate", step=total_steps, total=total_steps,
                       epoch_start=t0, train_sec=train_sec)
        p_raw = p_ema = float("nan")
        if epoch % args.val_every == 0 or epoch == args.epochs:
            if not args.val_ema_only:
                p_raw, _ = validate(gen, va_noisy, va_clean, h, device, n_jobs)
            p_ema, _ = validate(ema, va_noisy, va_clean, h, device, n_jobs)
            if not (np.isfinite(p_raw) or np.isfinite(p_ema)):     # 발산: last.pt를 덮어쓰지 않고 중단
                raise SystemExit(f"Error: epoch {epoch} val PESQ가 NaN (가중치 발산) — 저장하지 않고 종료")
            which, p_ep = ("ema", p_ema) if (not np.isfinite(p_raw) or p_ema >= p_raw) else ("raw", p_raw)
            improved = p_ep > best["pesq"]
            if improved:
                stale = 0 if p_ep > best["pesq"] + args.min_delta else stale + 1
                best = {"pesq": p_ep, "epoch": epoch, "which": which}
                torch.save({"generator": (ema if which == "ema" else gen).state_dict(), "batch_first": args.batch_first},
                           out / "g_best.tmp")
                os.replace(out / "g_best.tmp", out / "g_best")
            else:
                stale += 1
        row = {"epoch": epoch, **{f"loss_{k}": v / max(n_steps, 1) for k, v in sums.items()},
               "val_pesq_raw": p_raw, "val_pesq_ema": p_ema, "lr_g": opt_g.param_groups[0]["lr"],
               "train_sec": train_sec, "val_sec": time.time() - t1, "pesq_skip": n_pesq_skip,
               "best_pesq": best["pesq"], "best_epoch": best["epoch"]}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        ck = {"gen": gen.state_dict(), "disc": disc.state_dict(), "ema": ema.state_dict(),
              "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "sch_g": sch_g.state_dict(),
              "sch_d": sch_d.state_dict(), "epoch": epoch, "history": history, "best": best,
              "lr_reset_epoch": lr_reset_epoch}
        torch.save(ck, out / "last.tmp")
        os.replace(out / "last.tmp", last_path)
        (out / "best.json").write_text(json.dumps(best, indent=1))
        if args.snapshot_every > 0 and epoch % args.snapshot_every == 0:
            (out / "snapshots").mkdir(exist_ok=True)
            torch.save({"generator": ema.state_dict(), "batch_first": args.batch_first},
                       out / "snapshots" / f"ema_e{epoch}")
        print(f"epoch {epoch:3d} | loss_g {row['loss_g']:.4f} mag {row['loss_mag']:.4f} pha {row['loss_pha']:.3f} "
              f"metric {row['loss_metric']:.3f} | val PESQ raw {p_raw:.4f} ema {p_ema:.4f} | "
              f"best {best['pesq']:.4f}@{best['epoch']}({best['which']}) | {train_sec:.0f}s+{row['val_sec']:.0f}s",
              flush=True)
        write_progress(prog, epoch=epoch, epochs=args.epochs, phase="done", step=total_steps, total=total_steps,
                       epoch_start=t0, train_sec=train_sec, val_sec=row["val_sec"])
        if stale >= args.patience:
            print(f"early stop: {args.patience} epoch 동안 {args.min_delta} 이상 개선 없음", flush=True)
            break
        if (time.time() - started) / 3600 > args.max_hours:
            print("max_hours 도달 — 같은 out_dir로 다시 실행하면 이어서 학습합니다.", flush=True)
            break
    print(f"DONE best {best}", flush=True)


if __name__ == "__main__":
    main()
