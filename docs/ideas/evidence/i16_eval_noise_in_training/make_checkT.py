"""Time-split check set v5hu-T: the last 30% (by time) of every Hu-B file and of the NOISEX babble second half, mixed into the challenge
validation clean speech with the challenge SNR distribution (0/5/10/15 dB = 9/23/33.2/34.8%), exactly as build_v5hu.py. The first 70% of the
same files may be used for training (make_mix2.py with hu_trainpool). Speakers are disjoint (validation vs train), the noise *source* is the
same recording but a different, non-overlapping time span -> measures "evaluation noise used in training" without the identical samples.
usage: python make_checkT.py <for_claude dir> <check pool dir> <out dir> [n=400]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT, POOL, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
NCLIP = int(sys.argv[4]) if len(sys.argv) > 4 else 400
N = 48000
SNR_P = {0: 0.090, 5: 0.230, 10: 0.332, 15: 0.348}
rng = np.random.default_rng(20261211)
OUT.mkdir(parents=True, exist_ok=True)
pool = [(p.stem, sf.read(str(p), dtype="float64")[0]) for p in sorted(POOL.glob("*.wav"))]
va = pd.read_csv(ROOT / "validation" / "samples.csv", encoding="utf-8-sig")
cleans = [sf.read(str(ROOT / p), dtype="float64")[0] for p in va.clean_path]
counts = {s: int(round(NCLIP * p)) for s, p in SNR_P.items()}
counts[15] += NCLIP - sum(counts.values())
snrs = np.array([s for s, c in counts.items() for _ in range(c)])
rng.shuffle(snrs)
clean_order = np.concatenate([rng.permutation(len(cleans)) for _ in range(NCLIP // len(cleans) + 1)])[:NCLIP]
noise_order = np.concatenate([rng.permutation(len(pool)) for _ in range(NCLIP // len(pool) + 1)])[:NCLIP]
arr = np.zeros((NCLIP, 2, N), np.int16)
meta = []
for i in range(NCLIP):
    c = cleans[clean_order[i]]
    name, nz = pool[noise_order[i]]
    off = int(rng.integers(0, len(nz)))
    seg = np.take(nz, np.arange(off, off + N), mode="wrap")
    seg = seg / np.sqrt(np.mean(seg ** 2)) * np.sqrt(np.mean(c ** 2)) * 10 ** (-snrs[i] / 20)
    nf, cf = (c + seg) * 32768, c * 32768
    pk = max(np.abs(nf).max(), np.abs(cf).max()); s = 32767 / pk if pk > 32767 else 1.0
    arr[i, 0], arr[i, 1] = np.clip(np.round(nf * s), -32768, 32767), np.clip(np.round(cf * s), -32768, 32767)
    meta.append(dict(idx=i, snr_db=int(snrs[i]), noise=name, offset=off, clean_segment=va.segment_id[clean_order[i]]))
np.save(OUT / "v5huT_int16.npy", arr)
pd.DataFrame(meta).to_csv(OUT / "v5huT_samples.csv", index=False)
print("clips", NCLIP, "pool", [n for n, _ in pool], flush=True)
