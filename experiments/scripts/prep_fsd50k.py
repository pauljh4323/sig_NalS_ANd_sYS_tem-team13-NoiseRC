"""FSD50K 평가 분할을 잡음 풀로 변환한다 (16 kHz 모노 int16, RMS 정규화).

- 라이선스: CC0, CC-BY만 사용 (비상업 by-nc, sampling+ 제외)
- 사람 목소리 계열(Human_voice, Speech, Singing 등)은 잡음이 아니므로 제외
- 소리 종류(리프 라벨)의 25%를 통째로 평가 전용(heldout)으로 분리 -> 학습 풀에 절대 넣지 않음
출력(--out): fsd_train_int16.npy + fsd_train_index.csv, fsd_heldout_int16.npy + fsd_heldout_index.csv,
  --base 를 주면 기존 잡음 풀(noise_pool_int16.npy)에 학습용만 이어 붙인 noise_pool_int16.npy/index를 --out 에 쓴다.
사용: python prep_fsd50k.py --src /content/ext_data --out .../external/cache_v3 --base .../external/cache_v2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prep_ext_data import NOISE_RMS, SR, read16, to_i16, trim_silence

OK_LICENSE = ("publicdomain/zero", "licenses/by/")        # CC0, CC-BY (by-nc, sampling+ 는 불일치)
VOICE = {"Human_voice", "Speech", "Singing", "Whispering", "Laughter", "Crying_and_sobbing", "Conversation"}


def select(src, heldout_frac, seed):
    gt = pd.read_csv(src / "fsd50k_gt/FSD50K.ground_truth/eval.csv", dtype={"fname": str})
    info = json.load(open(src / "fsd50k_meta/FSD50K.metadata/eval_clips_info_FSD50K.json"))
    gt["license"] = gt.fname.map(lambda f: info[f]["license"])
    gt["labels"] = gt.labels.str.split(",")
    gt["leaf"] = gt.labels.str[0]
    n0 = len(gt)
    gt = gt[gt.license.map(lambda s: any(k in s for k in OK_LICENSE))]
    gt = gt[~gt.labels.map(lambda ls: bool(VOICE & set(ls)))].reset_index(drop=True)
    leaves = sorted(gt.leaf.unique())
    rng = np.random.default_rng(seed)
    held = set(rng.permutation(leaves)[:int(round(len(leaves) * heldout_frac))])
    gt["heldout"] = gt.leaf.isin(held)
    print(f"클립 {n0} -> 라이선스·목소리 필터 후 {len(gt)} | 소리 종류 {len(leaves)}개 중 평가 전용 {len(held)}개", flush=True)
    return gt


def pack(rows, wav_dir, out_npy, out_csv, tag):
    chunks, idx, pos = [], [], 0
    for r in rows.itertuples():
        x = trim_silence(read16(wav_dir / f"{r.fname}.wav"))
        if len(x) < SR or not np.isfinite(x).all():
            continue
        a = to_i16(x, NOISE_RMS)
        chunks.append(a)
        idx.append({"source": "fsd50k", "file": f"{r.fname}.wav", "start": pos, "length": len(a), "label": r.leaf})
        pos += len(a)
    np.save(out_npy, np.concatenate(chunks))
    pd.DataFrame(idx).to_csv(out_csv, index=False)
    print(f"[{tag}] 파일 {len(idx)}개, {pos / SR / 3600:.2f} h, 소리 종류 {len({i['label'] for i in idx})}개", flush=True)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", type=Path, help="기존 잡음 풀 폴더 (학습용을 이어 붙여 합친 풀을 --out 에 저장)")
    ap.add_argument("--heldout_frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wav = args.src / "fsd50k_eval/FSD50K.eval_audio"
    gt = select(args.src, args.heldout_frac, args.seed)
    gt.drop(columns=["labels"]).to_csv(args.out / "fsd_selection.csv", index=False)
    pack(gt[~gt.heldout], wav, args.out / "fsd_train_int16.npy", args.out / "fsd_train_index.csv", "train")
    pack(gt[gt.heldout], wav, args.out / "fsd_heldout_int16.npy", args.out / "fsd_heldout_index.csv", "heldout")
    if args.base:
        base = np.load(args.base / "noise_pool_int16.npy")
        bi = pd.read_csv(args.base / "noise_pool_index.csv")
        fi = pd.read_csv(args.out / "fsd_train_index.csv")
        fi["start"] += len(base)
        merged = np.concatenate([base, np.load(args.out / "fsd_train_int16.npy")])
        np.save(args.out / "noise_pool_int16.npy", merged)
        pd.concat([bi, fi[bi.columns]]).to_csv(args.out / "noise_pool_index.csv", index=False)
        print(f"합친 풀: {len(merged) / SR / 3600:.2f} h", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
