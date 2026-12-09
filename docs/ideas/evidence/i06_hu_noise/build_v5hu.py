"""v5hu = noise-unseen evaluation set: noises that are NOT in the challenge training set (Hu 26 files + NOISEX babble), split
into A (training candidates) and B (evaluation only, never used for training), mixed into the challenge validation clean speech.

Noise pool (all absent from the challenge train split; see 33_hu/match_per_sample.csv):
  Hu N001-N017 (crowd_noise), N083-085 (cough), N087 (snore), N089-090 (click), N091-092 (yawn), N093 (cry);
  Hu n7 and n9 are the same audio -> one group (stays on one side). NOISEX-92 babble: first half of the file -> A, second half -> B.
Split: seed 20261210, stratified by Hu folder (each folder's groups are shuffled and halved; the odd one goes to a random side).
Mixing (as the challenge): 3 s, 16 kHz, noisy = clean + noise, SNR = whole-clip power SNR (exact), SNR drawn from the challenge
distribution (0/5/10/15 dB = 9.0/23.0/33.2/34.8%), noise = circularly tiled file at a random offset, int16.
usage: python build_v5hu.py <for_claude dir> <hu dir> <babble.mat> <out dir> [n_clips=400]
"""
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import soundfile as sf
from scipy.signal import resample_poly

ROOT, HU, BAB, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
NCLIP = int(sys.argv[5]) if len(sys.argv) > 5 else 400
SEED, SR, N = 20261210, 16000, 48000
ABSENT = set(range(1, 18)) | {83, 84, 85, 87, 89, 90, 91, 92, 93}
SNR_P = {0: 0.090, 5: 0.230, 10: 0.332, 15: 0.348}  # train+validation (1460 files)
rng = np.random.default_rng(SEED)


def load16(p):
    x, sr = sf.read(str(p), dtype="float64")
    g = gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g)


# ---- noise groups ---------------------------------------------------------------------------------------
files = []
for p in sorted(HU.glob("*/*.wav")):
    num = int(re.search(r"[nN](\d+)\.wav$", p.name).group(1))
    if num in ABSENT:
        files.append((p.parent.name, num, p))
assert len(files) == 26, len(files)
groups = {}  # (folder, canonical num) -> list of files; n9 is a copy of n7
for folder, num, p in files:
    groups.setdefault((folder, 7 if num == 9 else num), []).append((num, p))
side = {}
for folder in sorted({k[0] for k in groups}):
    keys = sorted(k for k in groups if k[0] == folder)
    perm = [keys[i] for i in rng.permutation(len(keys))]
    half = len(perm) // 2
    a_n = half + (len(perm) % 2) * int(rng.integers(0, 2))
    for i, k in enumerate(perm):
        side[k] = "A" if i < a_n else "B"
rows = []
for k, v in sorted(groups.items()):
    for num, p in v:
        rows.append(dict(source="hu", folder=k[0], hu_number=num, file=f"{p.parent.name}/{p.name}", group=f"{k[0]}:n{k[1]}", split=side[k]))
bab = scipy.io.loadmat(BAB)["babble"][:, 0]
bab = resample_poly(bab / np.abs(bab).max(), 800, 999)  # 19.98 kHz -> 16 kHz (as make_ood_eval.py)
half_b = len(bab) // 2
rows.append(dict(source="noisex", folder="babble", hu_number=-1, file="babble.mat[:half]", group="babble:first_half", split="A"))
rows.append(dict(source="noisex", folder="babble", hu_number=-1, file="babble.mat[half:]", group="babble:second_half", split="B"))
split_df = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
split_df.to_csv(OUT / "noise_split_AB.csv", index=False)

pool_B, seen_groups = [], set()
for r in split_df.itertuples():  # one entry per group (n7 and n9 are the same audio)
    if r.split == "B" and r.group not in seen_groups:
        seen_groups.add(r.group)
        pool_B.append((r.group, load16(HU / r.file) if r.source == "hu" else bab[half_b:]))
print("B noise groups:", [g for g, _ in pool_B], flush=True)

# ---- mixtures -------------------------------------------------------------------------------------------
va = pd.read_csv(ROOT / "validation" / "samples.csv", encoding="utf-8-sig")
cleans = [sf.read(str(ROOT / p), dtype="float64")[0] for p in va.clean_path]
counts = {s: int(round(NCLIP * p)) for s, p in SNR_P.items()}
counts[15] += NCLIP - sum(counts.values())
snrs = np.array([s for s, c in counts.items() for _ in range(c)])
rng.shuffle(snrs)
clean_order = np.concatenate([rng.permutation(len(cleans)) for _ in range(NCLIP // len(cleans) + 1)])[:NCLIP]
noise_order = np.concatenate([rng.permutation(len(pool_B)) for _ in range(NCLIP // len(pool_B) + 1)])[:NCLIP]
arr = np.zeros((NCLIP, 2, N), np.int16)
meta, nclip = [], 0
for i in range(NCLIP):
    c = cleans[clean_order[i]]
    gname, nz = pool_B[noise_order[i]]
    off = int(rng.integers(0, len(nz)))
    seg = np.take(nz, np.arange(off, off + N), mode="wrap")
    seg = seg / np.sqrt(np.mean(seg ** 2)) * np.sqrt(np.mean(c ** 2)) * 10 ** (-snrs[i] / 20)
    noisy_f, clean_f = c * 32768, c * 32768  # float domain in int16 units
    noisy_f = noisy_f + seg * 32768
    scale = 1.0
    peak = max(np.abs(noisy_f).max(), np.abs(clean_f).max())
    if peak > 32767:
        scale = 32767 / peak
        nclip += 1
    arr[i, 0] = np.clip(np.round(noisy_f * scale), -32768, 32767)
    arr[i, 1] = np.clip(np.round(clean_f * scale), -32768, 32767)
    meta.append(dict(idx=i, snr_db=int(snrs[i]), noise_group=gname, noise_offset=off, clean_segment=va.segment_id[clean_order[i]],
                     speaker=va.segment_id[clean_order[i]].split("_")[0], rescaled=scale != 1.0))
np.save(OUT / "v5hu_int16.npy", arr)
pd.DataFrame(meta).to_csv(OUT / "v5hu_samples.csv", index=False)
m = pd.DataFrame(meta)
print("clips", NCLIP, "| SNR counts", m.snr_db.value_counts().sort_index().to_dict(), "| clips rescaled for int16 headroom:", nclip)
print("per noise group", m.noise_group.value_counts().to_dict())
n = arr[:, 0].astype(np.float64) - arr[:, 1].astype(np.float64)
meas = 10 * np.log10((arr[:, 1].astype(np.float64) ** 2).mean(1) / (n ** 2).mean(1))
print("measured SNR - target: mean %.4f max|.| %.4f" % ((meas - m.snr_db).mean(), np.abs(meas - m.snr_db).max()))
