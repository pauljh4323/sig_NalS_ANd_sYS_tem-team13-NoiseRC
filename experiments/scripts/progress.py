"""학습 진행 막대. 사용: python progress.py [--run ft02_dns_ext] [--watch]

runs/<run>/progress.json (학습 스크립트가 4 step마다 기록)을 읽어 현재 epoch의 진행률, 남은 시간, 학습이 실제로 움직이는지를 보여 준다.
progress.json이 없거나 오래됐으면 마지막 epoch 저장 시각과 평소 epoch 시간으로 추정해서 "추정"이라고 표시한다.
Drive 동기화 때문에 표시가 최대 1~2분 늦을 수 있다.
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def fmt(sec):
    sec = int(max(sec, 0))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def bar(frac, width=28):
    n = int(round(frac * width))
    return "█" * n + "░" * (width - n)


def expected_epoch_sec(run):
    rows = list(csv.DictReader(open(run / "history.csv", encoding="utf-8")))
    secs = [float(r["train_sec"]) + (float(r["val_sec"]) if r["val_sec"] else 0) for r in rows if r.get("train_sec")]
    return statistics.median(secs[-3:]) if secs else None, (int(float(rows[-1]["epoch"])) if rows else 0)


def render(run):
    now = time.time()
    f = run / "progress.json"
    p = json.loads(f.read_text()) if f.is_file() else None
    if p and now - p["updated"] < 900 or (p and p["phase"] != "done"):
        age = now - p["updated"]
        if p["phase"] == "train":
            frac = p["step"] / p["total"]
            el = p["updated"] - p["epoch_start"]
            eta = el / p["step"] * (p["total"] - p["step"]) if p["step"] else None
            state = "진행 중" if age < 120 else f"⚠ {fmt(age)}째 갱신 없음 (멈췄을 수 있음)"
            return (f"epoch {p['epoch']}/{p['epochs']} 학습 [{bar(frac)}] {frac * 100:3.0f}%  step {p['step']}/{p['total']}"
                    f" | 경과 {fmt(el)} | 남은 약 {fmt(eta) if eta is not None else '?'} | 마지막 갱신 {fmt(age)} 전 → {state}")
        if p["phase"] == "validate":
            state = "진행 중" if age < 300 else f"⚠ {fmt(age)}째 갱신 없음"
            return f"epoch {p['epoch']}/{p['epochs']} 검증 중 [{bar(1.0)}] 학습 {fmt(p['train_sec'])} 완료 | 검증 시작 {fmt(age)} 전 → {state}"
        return f"epoch {p['epoch']}/{p['epochs']} 완료 (학습 {fmt(p['train_sec'])}, 검증 {fmt(p.get('val_sec', 0))}) | 다음 epoch 시작 대기 {fmt(age)}"
    # 추정: progress.json이 없는 학습(예전 코드로 시작한 것)
    exp, last_epoch = expected_epoch_sec(run)
    if exp is None:
        return "기록 없음"
    el = now - (run / "last.pt").stat().st_mtime
    frac = min(el / exp, 0.99)
    state = "진행 중으로 추정" if el < exp * 1.6 else f"⚠ 예상보다 {fmt(el - exp)} 넘게 걸림 (멈췄을 수 있음)"
    return (f"[추정] epoch {last_epoch + 1} [{bar(frac)}] 약 {frac * 100:3.0f}% | 경과 {fmt(el)} / 평소 {fmt(exp)} → {state}"
            f"  (정확한 막대는 다음 재시작부터)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ft02_dns_ext")
    ap.add_argument("--watch", action="store_true", help="3초마다 갱신 (Ctrl+C로 종료)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run = HERE / "runs" / args.run
    if not args.watch:
        print(render(run))
        return
    try:
        while True:
            print("\r" + render(run).ljust(170), end="", flush=True)
            time.sleep(3)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
