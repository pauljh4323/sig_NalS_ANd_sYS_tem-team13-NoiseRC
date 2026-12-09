"""Prepare the Hu A/B noises for the post-filter retraining (I07): resample the unseen Hu files to 16 kHz mono wavs, write the
train-pool lists, and (optionally) cut NOISEX babble into its two halves.

  data_ext/hu/<folder>/n<number>.wav     16 kHz mono 16-bit, only the 26 Hu files that are NOT in the challenge training set
  data_ext/hu/babble/babble_A.wav        first half of NOISEX-92 babble (optional, --babble babble.mat)
  data_ext/hu/babble/babble_B.wav        second half (evaluation only in stage 1)
  splits/gen/hu_train_pool_A.txt         stage 1 list (A only; line format = splits/gen/esc50_train_pool.txt: "hu/<folder>/n<k>.wav")
  splits/gen/hu_train_pool_AB.txt        stage 2 list (A + B + both babble halves)
  hu_number_noise_code_map.csv           Hu number <-> challenge noise_code (N<3 digits>), in training or not, split A/B

Hu source: hf download s3prl/Nonspeech --repo-type dataset --local-dir <HU_RAW>   (101 wav at 20 kHz; n88 is in both click/ and
laugh/ with the same audio; the folder click/ is used). n7 and n9 are the same audio and stay on the same side (B).
babble: http://spib.linse.ufsc.br/data/noise/babble.mat (19.98 kHz, resampled 800/999 as scripts/make_ood_eval.py did).
usage: python prepare_hu.py <HU_RAW> <split_AB.csv> <out dir> [babble.mat]
"""
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

RAW, SPLIT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BABBLE = sys.argv[4] if len(sys.argv) > 4 else None
SR = 16000
sp = pd.read_csv(SPLIT)
hu = sp[sp.source == "hu"].copy()
rows, listA, listAB = [], [], []
for r in hu.itertuples():
    src = RAW / r.file
    x, sr = sf.read(str(src), dtype="float64")
    g = gcd(SR, sr)
    y = resample_poly(x, SR // g, sr // g)
    rel = f"hu/{r.folder}/n{r.hu_number}.wav"
    dst = OUT / "data_ext" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y, SR, subtype="PCM_16")
    (listA if r.split == "A" else []).append(rel)
    listAB.append(rel)
    rows.append(dict(hu_number=r.hu_number, noise_code=f"N{r.hu_number:03d}", hu_folder=r.folder, in_challenge_training=False,
                     split=r.split, file_16k=rel, same_audio_as=("n9" if r.hu_number == 7 else "n7" if r.hu_number == 9 else "")))
if BABBLE:
    import scipy.io
    b = scipy.io.loadmat(BABBLE)["babble"][:, 0]
    b = resample_poly(b / np.abs(b).max(), 800, 999)
    h = len(b) // 2
    for name, seg, side in (("babble_A.wav", b[:h], "A"), ("babble_B.wav", b[h:], "B")):
        rel = f"hu/babble/{name}"
        dst = OUT / "data_ext" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), seg * 0.9 / np.abs(seg).max(), SR, subtype="PCM_16")
        (listA if side == "A" else []).append(rel)
        listAB.append(rel)
        rows.append(dict(hu_number="", noise_code="NOISEX:babble", hu_folder="babble", in_challenge_training=False, split=side,
                         file_16k=rel, same_audio_as=""))
(OUT / "splits" / "gen").mkdir(parents=True, exist_ok=True)
(OUT / "splits" / "gen" / "hu_train_pool_A.txt").write_text("\n".join(sorted(listA)) + "\n", encoding="utf-8")
(OUT / "splits" / "gen" / "hu_train_pool_AB.txt").write_text("\n".join(sorted(listAB)) + "\n", encoding="utf-8")
m = pd.DataFrame(rows).sort_values(["split", "hu_folder", "hu_number"])
m.to_csv(OUT / "hu_unseen_split_map.csv", index=False)
print("unseen noises:", len(m), "| A:", int((m.split == "A").sum()), "| B:", int((m.split == "B").sum()), "| out:", OUT)
