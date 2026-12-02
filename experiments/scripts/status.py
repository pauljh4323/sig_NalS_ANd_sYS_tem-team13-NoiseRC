"""Colab 현황 진행 막대 (텍스트만). 사용: `import status; status.show()` 한 번 / `status.watch()` 자동 갱신.

보여 주는 것
  - 학습: progress.py 와 같은 epoch 진행 막대 (runs/<run>/progress.json)
  - 백그라운드 작업(다운로드·평가·추론): /content/*.log 에서 마지막 'k/n' 을 읽어 막대로 표시
    상태: 진행 중(프로세스 있음) / 완료(ALLDONE·done: 로그) / 멈춤(프로세스 없는데 완료 표시도 없음)
Drive 동기화 때문에 학습 막대는 최대 1~2분 늦을 수 있다.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

C = Path("/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude/colab")
sys.path.insert(0, str(C))
import progress as P  # noqa: E402

RUNS = ["ft03_tune_wide"]                      # 현재 보는 학습 폴더(runs/ 아래)
# 이름: (로그 파일, 프로세스 검색 패턴)
JOBS = {
    "잡음 다운로드": ("/content/fetch_test.log", "fetch_test_noise"),
    "v4 평가셋": ("/content/v4_build.log", "make_ood_eval_v4"),
    "앙상블 탐색": ("/content/ens_search.log", "ens_search.py"),
    "통합 추론 검증": ("/content/ens_run.log", "main_ensemble"),
    "v3 평가": ("/content/v3_eval.log", "eval_ood|eval_team13"),
    "검증셋 확인": ("/content/val_check.log", "eval_ood|eval_team13"),
}
DONE_MARKS = ("ALLDONE", "done:")
RATIO = re.compile(r"(\d+)\s*/\s*(\d+)")


def alive(pattern):
    return bool(subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split())


def job_line(name, log, pattern, now):
    f = Path(log)
    if not f.is_file():
        return None
    text = f.read_text(errors="ignore")
    tail = [line for line in text.strip().splitlines() if line.strip()]
    last = tail[-1].strip()[:70] if tail else ""
    ratios = RATIO.findall(text)
    done, running = any(m in text for m in DONE_MARKS), alive(pattern)
    state = "진행 중" if running else ("완료" if done else "⚠ 멈춤")
    frac = 1.0 if done and not running else None
    if ratios and not (done and not running):
        k, n = map(int, ratios[-1])
        frac = min(k / n, 1.0) if n else None
    barstr = f"[{P.bar(frac)}] {frac * 100:3.0f}%" if frac is not None else "[" + "·" * 28 + "]  ?%"
    return f"{name:<8} {barstr}  {state:<6} | 로그 {P.fmt(time.time() - f.stat().st_mtime)} 전 | {last}"


def show():
    now = time.time()
    lines = []
    for run in RUNS:
        d = C / "runs" / run
        if d.is_dir():
            try:
                if alive("train_mpsenet_ft.py"):
                    lines.append(f"학습 {run}: {P.render(d)}")
                else:                                   # 멈춘 학습의 옛 progress.json 을 진행 중처럼 보이지 않게
                    age = now - (d / "progress.json").stat().st_mtime if (d / "progress.json").is_file() else 0
                    lines.append(f"학습 {run}: 중단됨 (프로세스 없음, 마지막 기록 {P.fmt(age)} 전)")
            except Exception as exc:  # noqa: BLE001
                lines.append(f"학습 {run}: 읽기 실패 ({type(exc).__name__})")
    for name, (log, pat) in JOBS.items():
        s = job_line(name, log, pat, now)
        if s:
            lines.append(s)
    print(time.strftime("%H:%M:%S"), "현황")
    print("\n".join(lines) if lines else "표시할 작업 없음")


def watch(interval=5, seconds=600):
    """interval초마다 갱신. seconds 뒤 자동 종료(Colab 셀을 계속 점유하지 않도록)."""
    from IPython.display import clear_output
    end = time.time() + seconds
    try:
        while time.time() < end:
            clear_output(wait=True)
            show()
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
