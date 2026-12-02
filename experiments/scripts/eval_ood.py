"""일반화 평가셋(make_ood_eval.py 결과)으로 모델별 PESQ-WB / SI-SDR 비교.

사용:
    python eval_ood.py --infer_dir /content/submission --ood_dir .../results/06_ood_eval --out .../results/06_ood_eval/scores.csv \
        --model e118=.../weights/g_best --model e176=.../runs/scratch03_pesq/g_best --model pretrained=.../g_best_dns [--pcs 0.5]
각 모델을 TTA 4로 추론한다(--pcs 로 후처리 강도 추가 가능). 'noisy' 행은 처리 전 입력의 점수.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from pesq import pesq

q16 = lambda y: (np.clip(y, -1, 1) * 32767).astype(np.int16).astype(np.float32) / 32768


def si_sdr(ref, est):
    ref, est = ref - ref.mean(), est - est.mean()
    s = (est @ ref) / (ref @ ref + 1e-12) * ref
    return 10 * np.log10((s @ s) / ((est - s) @ (est - s) + 1e-12))


def score(clean, est):
    p = np.array(Parallel(n_jobs=-1)(delayed(pesq)(16000, c, q16(e), "wb") for c, e in zip(clean, est)))
    return p, np.array([si_sdr(c, q16(e)) for c, e in zip(clean, est)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer_dir", required=True, type=Path)
    ap.add_argument("--ood_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", action="append", default=[], help="이름=가중치경로")
    ap.add_argument("--pcs", type=float, nargs="*", default=[], help="추가로 평가할 PCS 강도")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sys.path.insert(0, str(args.infer_dir))
    import infer
    sys.path.insert(0, str(Path(__file__).parent))
    from eval_snapshots import pcs

    arr = np.load(args.ood_dir / "ood_int16.npy").astype(np.float32) / 32768
    meta = pd.read_csv(args.ood_dir / "ood_samples.csv")
    noisy, clean = arr[:, 0], arr[:, 1]
    rows = []

    def add(name, est):
        p, d = score(clean, est)
        df = meta.assign(pesq=p, si_sdr=d)
        rows.append({"model": name, "group": "all", "key": "", "n": len(df), "pesq": p.mean(), "si_sdr": d.mean()})
        for col in ("split", "snr_db", "noise"):
            for k, g in df.groupby(col):
                rows.append({"model": name, "group": col, "key": k, "n": len(g), "pesq": g.pesq.mean(), "si_sdr": g.si_sdr.mean()})
        print(f"{name:24s} PESQ {p.mean():.4f}  SI-SDR {d.mean():6.2f}", flush=True)

    add("noisy", noisy)
    cache = {}                                                # 경로 -> TTA4 출력 (앙상블에서 같은 모델 재추론 방지)

    def load_zip(path):                                       # ZipEnhancer(Apache-2.0, modelscope 패키지 필요): 같은 STFT·정규화, forward가 5개 값을 돌려줌
        import json
        from modelscope.models.audio.ans.zipenhancer import AttrDict, ZipEnhancer
        c = json.load(open(Path(path).with_name("configuration.json")))["model"]
        net = ZipEnhancer(AttrDict({k: c[k] for k in ("num_tsconformers", "dense_channel", "former_conf", "batch_first", "model_num_spks")}))
        net.load_state_dict(torch.load(path, map_location="cpu")["generator"])

        class Wrap(torch.nn.Module):
            batch_first = True

            def __init__(self):
                super().__init__()
                self.net = net                                  # 하위 모듈로 등록해야 .to(device)가 가중치를 옮김

            def forward(self, mag, pha):
                return self.net(mag, pha)[:3]
        return Wrap().to(args.device).eval()

    def run(path):
        if path not in cache and path.endswith(".pth"):          # URGENT25 TF-GridNetV3 (TTA 없음: 입력당 1회 추론)
            import urgent_adapter
            net = urgent_adapter.load(path, args.device)
            cache[path] = np.stack([urgent_adapter.enhance(net, x, args.device) for x in noisy])
            del net
            torch.cuda.empty_cache() if args.device == "cuda" else None
        if path not in cache:
            if path.endswith("pytorch_model.bin"):
                import json, types
                h = types.SimpleNamespace(**json.load(open(args.infer_dir / "third_party/MP-SENet/config.json")))
                model = load_zip(path)
            else:
                model, h = infer.load_model(Path(path), args.infer_dir / "third_party/MP-SENet/config.json", args.device)
            cache[path] = np.stack([infer.enhance(model, h, x, args.device, 4) for x in noisy])
            del model
            torch.cuda.empty_cache() if args.device == "cuda" else None
        return cache[path]

    for spec in args.model:
        name, paths = spec.split("=", 1)
        # 앙상블: 경로@가중치+경로@가중치 (가중치 생략 시 균등). 파형 평균 = 복소 STFT 평균 (iSTFT가 선형)
        parts = [(p.rsplit("@", 1) + ["1"])[:2] if "@" in p else [p, "1"] for p in paths.split("+")]
        w = np.array([float(x[1]) for x in parts]); w = w / w.sum()
        est = sum(wi * run(p[0]) for wi, p in zip(w, parts))
        add(f"{name}+tta4", est)
        for a in args.pcs:
            add(f"{name}+tta4+pcs{a}", np.stack([pcs(y, a) for y in est]))
        pd.DataFrame(rows).to_csv(args.out, index=False)    # 모델마다 중간 저장
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
