"""torch.compile 시험: 사전학습 MP-SENet 생성기(배치 1, 2초 구간)의 forward+backward를 모드별로 비교한다.

측정: 컴파일 시간, step당 시간(워밍업 제외, 반복 평균±표준편차), 같은 입력에서 compile 없음 대비 출력 차이와 기울기 코사인 유사도.
학습을 멈춘 상태의 GPU에서 돌려야 시간이 정확하다. 결과는 --out 의 CSV 한 줄씩.
사용: python bench_compile.py --data_dir /content/data --init .../g_best_dns --config .../config.json --out .../summary.csv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import train_mpsenet_ft as T


def make_inputs(data_dir, h, device, n=6, seg=32000):
    x = np.load(Path(data_dir) / "validation_int16.npy")[:n].astype(np.float32) / 32768
    noisy, clean = torch.from_numpy(x[:, 0, :seg]).to(device), torch.from_numpy(x[:, 1, :seg]).to(device)
    norm = torch.sqrt(seg / (noisy ** 2).sum(1, keepdim=True).clamp(min=1e-8))
    noisy, clean = noisy * norm, clean * norm
    n_mag, n_pha, _ = T.mag_pha_stft(noisy, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
    c_mag, _, c_com = T.mag_pha_stft(clean, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
    return n_mag, n_pha, c_mag, c_com


def step(fwd, gen, n_mag, n_pha, c_mag, c_com, k):
    gen.zero_grad(set_to_none=True)
    mag, pha, com = fwd(n_mag[k:k + 1], n_pha[k:k + 1])
    loss = F.mse_loss(mag.float(), c_mag[k:k + 1]) + F.mse_loss(com.float(), c_com[k:k + 1])
    loss.backward()
    return mag.detach()


def grads(gen):
    return torch.cat([p.grad.flatten() for p in gen.parameters() if p.grad is not None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--modes", nargs="+", default=["eager", "default", "reduce-overhead"])
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    h = T.AttrDict(json.loads(Path(args.config).read_text()))
    gen = T.build_generator(h, False, device)                      # 사전학습 가중치는 batch_first 없는 원본 구조
    gen.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["generator"])
    gen.eval()                                                      # 비교를 결정적으로 (학습 모드의 무작위성 제거)
    for m in gen.modules():                                         # cudnn GRU는 학습 모드에서만 역전파 가능 (GRU dropout은 0)
        if isinstance(m, torch.nn.GRU):
            assert m.dropout == 0
            m.train()
    n_mag, n_pha, c_mag, c_com = make_inputs(args.data_dir, h, device)

    step(gen, gen, n_mag, n_pha, c_mag, c_com, 0)
    ref_out = step(gen, gen, n_mag, n_pha, c_mag, c_com, 1)
    ref_grad = grads(gen).clone()

    rows = []
    for mode in args.modes:
        row = {"mode": mode}
        try:
            fwd = gen if mode == "eager" else torch.compile(gen, mode=mode)
            t0 = time.time()
            out = step(fwd, gen, n_mag, n_pha, c_mag, c_com, 1)     # 컴파일은 첫 호출에서 일어남
            torch.cuda.synchronize()
            row["first_call_sec"] = round(time.time() - t0, 1)
            row["max_abs_diff_mag"] = float((out - ref_out).abs().max())
            row["grad_cosine"] = float(F.cosine_similarity(grads(gen), ref_grad, dim=0))
            per_step = []
            for _ in range(args.repeats):
                for k in range(args.warmup):
                    step(fwd, gen, n_mag, n_pha, c_mag, c_com, k % 6)
                torch.cuda.synchronize(); t0 = time.time()
                for k in range(args.steps):
                    step(fwd, gen, n_mag, n_pha, c_mag, c_com, k % 6)
                torch.cuda.synchronize()
                per_step.append((time.time() - t0) / args.steps)
            row.update(sec_per_step=round(float(np.mean(per_step)), 4), std=round(float(np.std(per_step)), 4),
                       max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        except Exception as e:                                      # 모드가 지원되지 않으면 그 사유를 기록
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        rows.append(row)
        print(row, flush=True)
        torch._dynamo.reset()
    df = pd.DataFrame(rows)
    if "sec_per_step" in df and (df["mode"] == "eager").any():
        base = float(df.loc[df["mode"] == "eager", "sec_per_step"].iloc[0])
        df["speedup_vs_eager"] = (base / df["sec_per_step"]).round(3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
