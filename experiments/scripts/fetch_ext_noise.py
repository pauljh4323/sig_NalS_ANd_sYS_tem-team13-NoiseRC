"""학습용 외부 잡음 내려받기: DEMAND(Zenodo 1227121, CC BY 4.0) 16 kHz ch01 중 평가셋(make_ood_eval.py)에 쓰지 않은 9곳.

평가셋 오염을 막기 위해 make_ood_eval.DEMAND(평가용 8곳)와 겹치지 않는 환경만 받는다.
사용: python fetch_ext_noise.py --out /content/ext_train
"""
import argparse
import io
import zipfile
from pathlib import Path

from make_ood_eval import DEMAND as EVAL_ENVS, demand_links, fetch

TRAIN_ENVS = ["DKITCHEN", "DLIVING", "NFIELD", "NPARK", "OHALLWAY", "OOFFICE", "PSTATION", "TBUS", "TMETRO"]
assert not set(TRAIN_ENVS) & set(EVAL_ENVS)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    links = demand_links()
    for name in TRAIN_ENVS:
        f = out / f"{name}_ch01.wav"
        if f.is_file():
            continue
        z = zipfile.ZipFile(io.BytesIO(fetch(links[f"{name}_16k.zip"])))
        f.write_bytes(z.read(next(n for n in z.namelist() if n.endswith("ch01.wav"))))
        print("saved", f.name, flush=True)
