"""학습과 병행하는 스냅샷 평가 (CPU 전용, 학습 GPU를 쓰지 않음).

runs/<RUN>/snapshots/ema_eN 마다 다음 두 가지를 TTA 4로 추론하고 PCS 강도별 검증 PESQ-WB를 기록한다.
  - 단일: ema_eN
  - 가중치 평균: N 이하 최근 3개 스냅샷의 평균

제출 폴더와 실행 폴더는 읽기만 하고, 결과와 평균 가중치는 --out 에만 쓴다.

사용:
    python eval_snapshots.py --data_dir /content/data --run_dir .../runs/scratch02_lr_reset \
        --infer_dir /content/submission --out .../results/03_snapshot_eval [--min_epoch 140] [--limit 4 --once]
종료: <out>/STOP 파일을 만들면 현재 작업을 마친 뒤 끝난다.
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from pesq import pesq

ALPHAS = (0.0, 0.3, 0.5, 0.6, 0.75, 0.9)
# Perceptual Contrast Stretching (Chao et al., 2022)의 대역별 강조 계수 (n_fft 400)
PCS_BANDS = ((3, 5, 1.070175439), (5, 8, 1.182456140), (8, 10, 1.287719298), (10, 110, 1.4),
             (110, 130, 1.322807018), (130, 160, 1.238596491), (160, 190, 1.161403509), (190, 201, 1.077192982))


def pcs(x, alpha):
    if alpha == 0:
        return np.clip(x, -1, 1)
    w = torch.ones(201)
    for a, b, v in PCS_BANDS:
        w[a:b] = v
    win = torch.hamming_window(400)
    spec = torch.stft(torch.from_numpy(x), 400, 100, 400, win, center=True, return_complex=True)
    mag = torch.expm1((1 + alpha * (w[:, None] - 1)) * torch.log1p(spec.abs()))
    y = torch.istft(torch.polar(mag, spec.angle()), 400, 100, 400, win, center=True, length=len(x)).numpy()
    return y * min(1.0, 0.99 / max(float(np.abs(y).max()), 1e-9))


def pesq_pcm16(ref, deg):
    return pesq(16000, ref, (deg * 32767).astype(np.int16).astype(np.float32) / 32768, "wb")


def average_weights(paths):
    states = [torch.load(p, map_location="cpu", weights_only=False)["generator"] for p in paths]
    return {k: (sum(s[k] for s in states) / len(states)) if v.is_floating_point() else states[-1][k]
            for k, v in states[-1].items()}


def main():
    ap = argparse.ArgumentParser()
    for name in ("--data_dir", "--run_dir", "--infer_dir", "--out"):
        ap.add_argument(name, required=True, type=Path)
    ap.add_argument("--min_epoch", type=int, default=140)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(args.infer_dir))
    import infer

    val = np.load(args.data_dir / "validation_int16.npy").astype(np.float32) / 32768
    snr = pd.read_csv(args.data_dir / "validation_samples.csv").target_snr_db.to_numpy()
    if args.limit:
        val, snr = val[:args.limit], snr[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / "eval.csv"
    fields = ["name", "epoch", "n_files", "alpha", "pesq", "db0", "db5", "db10", "db15"]

    while not (args.out / "STOP").exists():
        done = set()
        if table.is_file():
            with open(table, newline="") as f:
                done = {r["name"] for r in csv.DictReader(f)}
        snaps = {}
        for p in (args.run_dir / "snapshots").glob("ema_e*"):
            m = re.fullmatch(r"ema_e(\d+)", p.name)
            if m and time.time() - p.stat().st_mtime > 60:   # 저장 중인 파일은 건너뜀
                snaps[int(m.group(1))] = p
        jobs = []
        for e in sorted((e for e in snaps if e >= args.min_epoch), reverse=True):   # 최신 epoch부터
            last = sorted(k for k in snaps if k <= e)[-3:]
            jobs.append((f"ema_e{e}", e, [snaps[e]]))
            if len(last) == 3:
                jobs.append(("avg_e" + "-".join(map(str, last)), e, [snaps[k] for k in last]))
        jobs = [j for j in jobs if j[0] not in done]

        if jobs:
            name, epoch, paths = jobs[0]
            t0 = time.time()
            weights = args.out / name
            torch.save({"generator": average_weights(paths), "batch_first": True}, weights)
            model, h = infer.load_model(weights, args.infer_dir / "third_party/MP-SENet/config.json", "cpu")
            est = np.stack([infer.enhance(model, h, x, "cpu", 4) for x in val[:, 0]])
            if len(paths) == 1:
                weights.unlink()                              # 단일 스냅샷은 원본이 run_dir에 있음
            rows = []
            for a in ALPHAS:
                s = np.array(Parallel(n_jobs=args.threads)(
                    delayed(pesq_pcm16)(c, pcs(y, a)) for c, y in zip(val[:, 1], est)))
                by_snr = {f"db{k}": float(s[snr == k].mean()) if (snr == k).any() else "" for k in (0, 5, 10, 15)}
                rows.append({"name": name, "epoch": epoch, "n_files": len(s), "alpha": a, "pesq": float(s.mean()), **by_snr})
            new = not table.is_file()
            with open(table, "a", newline="") as f:
                w = csv.DictWriter(f, fields)
                if new:
                    w.writeheader()
                w.writerows(rows)
            top = max(rows, key=lambda r: r["pesq"])
            print(f"EVAL {name}: tta4 {rows[0]['pesq']:.4f} | pcs {top['alpha']} {top['pesq']:.4f} "
                  f"| n={len(val)} | {time.time() - t0:.0f}s", flush=True)
        if args.once:
            break
        if not jobs:
            time.sleep(120)


if __name__ == "__main__":
    main()
