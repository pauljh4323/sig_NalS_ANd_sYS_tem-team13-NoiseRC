"""Near-duplicates inside the Hu collection: for every Hu file a, max normalised cross-correlation (all offsets, sign ignored)
of a (<= first 3 s at 16 kHz) against every other Hu file b (circularly tiled). Flags absent-from-training files that
are (near) copies of files that ARE in training.
usage: python dup_check.py <hu dir> <match_per_sample.csv> <out csv>"""
import re, sys
from math import gcd
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy import fft
from scipy.signal import resample_poly

HU, MATCH, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
SR, M = 16000, 1 << 18
files = {}
for p in sorted(HU.glob("*/*.wav")):
    num = int(re.search(r"[nN](\d+)\.wav$", p.name).group(1))
    x, sr = sf.read(str(p), dtype="float64"); g = gcd(SR, sr)
    files[f"{p.parent.name}/{p.name}"] = (num, resample_poly(x, SR // g, sr // g))
names = list(files)
train_nums = set(pd.read_csv(MATCH).query("split=='train'").code_num)
print("train codes", len(train_nums))
def tiled(x, n):
    return np.tile(x, int(np.ceil(n / len(x))) + 1)[:n]
rows = []
for a in names:
    xa = files[a][1][:48000]; na = np.linalg.norm(xa); fa = fft.rfft(xa, M)
    best = (0.0, None)
    for b in names:
        if b == a: continue
        xb = files[b][1]; L = len(xb); N = len(xa)
        t = tiled(xb, N + L); t2 = np.concatenate([[0.0], np.cumsum(t ** 2)])
        c = fft.irfft(fft.rfft(t, M) * np.conj(fa), M)[:L]
        win = t2[N:N + L] - t2[:L]
        v = float((np.abs(c) / (na * np.sqrt(np.maximum(win, 1e-12)))).max())
        if v > best[0]: best = (v, b)
    rows.append(dict(file=a, num=files[a][0], in_train=files[a][0] in train_nums, best_other=best[1],
                     best_other_num=files[best[1]][0], best_other_in_train=files[best[1]][0] in train_nums, corr=best[0]))
d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
print(d[~d.in_train].sort_values("corr", ascending=False).head(26).round(3).to_string())
print("pairs with corr >= 0.99:", d[d.corr >= 0.99][["file", "best_other"]].values.tolist())
