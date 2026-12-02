"""팀원 제출물(external/team13, BiGRU 마스크)을 우리 평가셋에서 채점한다.

팀원의 main.py와 같은 경로(configs/submission.yaml -> get_method)로 클립마다 추론한다. 가중치·코드는 수정하지 않는다.
출력 CSV는 eval_ood.py와 같은 형식(all/split/snr_db/noise)이라 scores_v2.csv 등과 바로 비교된다.
사용: python eval_team13.py --ood_dir .../results/08_ood_v2 --out .../results/08_ood_v2/scores_team13.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from eval_ood import score  # noqa: E402

TEAM = Path(__file__).parent / "external" / "team13"


def load_method():
    sys.path.insert(0, str(TEAM / "src"))
    from nrc.methods import get_method
    cfg = yaml.safe_load(open(TEAM / "configs" / "submission.yaml", encoding="utf-8"))
    params = dict(cfg.get("params") or {})
    params["weights"] = str(TEAM / params["weights"])      # 저장소 루트 기준 상대 경로를 절대 경로로
    return get_method(cfg["method"], **params)


def summarize(name, meta, p, d):
    df = meta.assign(pesq=p, si_sdr=d)
    rows = [{"model": name, "group": "all", "key": "", "n": len(df), "pesq": p.mean(), "si_sdr": d.mean()}]
    for col in ("split", "snr_db", "noise"):
        if col in df:
            rows += [{"model": name, "group": col, "key": k, "n": len(g), "pesq": g.pesq.mean(), "si_sdr": g.si_sdr.mean()}
                     for k, g in df.groupby(col)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ood_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", default="team13_gru_v8p2zw80")
    a = ap.parse_args()
    arr = np.load(a.ood_dir / "ood_int16.npy").astype(np.float32) / 32768
    meta = pd.read_csv(a.ood_dir / "ood_samples.csv")
    noisy, clean = arr[:, 0], arr[:, 1]
    method = load_method()
    t0 = time.time()
    est = np.stack([np.asarray(method(x.astype(np.float64), 16000))[: len(x)] for x in noisy]).astype(np.float32)
    print(f"추론 {len(noisy)}개 CPU {time.time() - t0:.0f}s", flush=True)
    p, d = score(clean, est)
    pd.DataFrame(summarize(a.name, meta, p, d)).to_csv(a.out, index=False)
    print(f"{a.name} PESQ {p.mean():.4f}  SI-SDR {d.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
