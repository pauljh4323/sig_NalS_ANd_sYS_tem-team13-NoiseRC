"""가중치 공간 조합으로 새 체크포인트를 만든다 (학습 없음).

  interp : 사전학습 A 와 미세조정 B 를 (1-alpha)*A + alpha*B 로 보간 (WiSE-FT 방식). 같은 초기값에서 출발한 두 모델만 가능.
  avg    : 여러 스냅샷의 가중치 평균.
사용:
  python make_soup.py interp --a g_best_dns --b snapshots/ema_e32 --alpha 0.7 --out soups/wise_a70
  python make_soup.py avg --inputs snapshots/ema_e24 snapshots/ema_e26 ... --out soups/avg_e24_33
출력은 {"generator": state_dict, "batch_first": False} (infer.load_model 이 읽는 형식).
"""
import argparse
from pathlib import Path

import torch


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert not ck.get("batch_first", False), "사전학습 구조(batch_first=False)만 지원"
    return ck["generator"]


def mix(sds, ws):
    out = {}
    for k, v in sds[0].items():
        out[k] = sum(w * sd[k].float() for w, sd in zip(ws, sds)).to(v.dtype) if v.is_floating_point() else v.clone()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["interp", "avg"])
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--inputs", nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.mode == "interp":
        sds, ws = [load(args.a), load(args.b)], [1 - args.alpha, args.alpha]
    else:
        sds = [load(p) for p in args.inputs]
        ws = [1 / len(sds)] * len(sds)
    assert all(sd.keys() == sds[0].keys() for sd in sds), "구조가 다른 체크포인트"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"generator": mix(sds, ws), "batch_first": False}, args.out)
    print("saved", args.out, "| 입력", len(sds), "개, 가중치", [round(w, 3) for w in ws])


if __name__ == "__main__":
    main()
