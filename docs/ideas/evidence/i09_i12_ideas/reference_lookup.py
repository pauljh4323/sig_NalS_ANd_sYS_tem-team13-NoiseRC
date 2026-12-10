"""MEASUREMENT ONLY (I12). Not for submission: needs the noise corpora at inference time and has not been cleared with the TA.

For every v5hu noisy clip find, among the known noise originals (Hu 101 files, NOISEX babble full recording, 14 other NOISEX types
if given), the file / offset / scale whose circularly tiled copy correlates best with the noisy clip (normalised cross-correlation
over all offsets; speech is nearly uncorrelated with the noise), subtract g * noise (LS gain) and score PESQ against the clean.
usage: python reference_lookup.py <v5hu_int16.npy> <v5hu_samples.csv> <hu dir> <babble.mat> <out dir> [noisex_pool_dir_or_-]
out  : lookup_perclip.csv (idx, snr_db, true noise_group, found file, best_ncc, lag, gain, pesq_noisy, pesq_sub), lookup_summary.txt
"""
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import soundfile as sf
from pesq import pesq
from scipy import fft
from scipy.signal import resample_poly

ARR, SAMPLES, HU, BAB, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
N, SR, THR = 48000, 16000, 0.06
OUT.mkdir(parents=True, exist_ok=True)


def load_hu():
    d = {}
    for p in sorted(HU.glob("*/*.wav")):
        x, sr = sf.read(str(p), dtype="float64")
        g = gcd(SR, sr)
        d[f"hu:{p.parent.name}/{p.name}"] = resample_poly(x, SR // g, sr // g)
    return d


refs = load_hu()
b = scipy.io.loadmat(BAB)["babble"][:, 0]
refs["noisex:babble"] = resample_poly(b / np.abs(b).max(), 800, 999)
print("references", len(refs), flush=True)


class Ref:
    def __init__(self, name, x):
        self.name, self.L = name, len(x)
        self.M = 1 << int(np.ceil(np.log2(N + len(x) + N)))
        t = np.tile(x, int(np.ceil((N + len(x)) / len(x))) + 1)[:N + len(x)]
        self.t = t
        self.F = fft.rfft(t, self.M)
        self.cs = np.concatenate([[0.0], np.cumsum(t ** 2)])

    def best(self, noisy_fft, nn):
        c = fft.irfft(self.F * np.conj(noisy_fft[self.M]), self.M)[:self.L]
        win = self.cs[N:N + self.L] - self.cs[:self.L]
        ncc = np.abs(c) / (nn * np.sqrt(np.maximum(win, 1e-12)))
        j = int(np.argmax(ncc))
        return float(ncc[j]), j, float(c[j] / max(win[j], 1e-12))


R = [Ref(k, v) for k, v in refs.items()]
sizes = sorted({r.M for r in R})
A = np.load(ARR, mmap_mode="r")
meta = pd.read_csv(SAMPLES)
rows = []
for i in range(len(A)):
    noisy = A[i, 0].astype(np.float64)
    clean = A[i, 1].astype(np.float64)
    nn = float(np.linalg.norm(noisy))
    nf = {m: fft.rfft(noisy, m) for m in sizes}
    res = [(r.best(nf, nn), r) for r in R]
    (ncc, lag, gain), r = max(res, key=lambda v: v[0][0])
    found = ncc >= THR
    p0 = pesq(16000, clean, noisy, "wb")
    if found:
        sub = noisy - gain * r.t[lag:lag + N]
        sub = np.clip(np.round(sub), -32768, 32767)
        p1 = pesq(16000, clean, sub, "wb")
    else:
        p1 = p0
    rows.append(dict(idx=i, snr_db=meta.snr_db[i], noise_group=meta.noise_group[i], found_file=r.name if found else "", best_ncc=ncc, lag=lag,
                     gain=gain, pesq_noisy=p0, pesq_sub=p1))
    if i % 25 == 0:
        print(i, round(ncc, 3), r.name, round(p0, 2), round(p1, 2), flush=True)
d = pd.DataFrame(rows)
d.to_csv(OUT / "lookup_perclip.csv", index=False)
d["found"] = d.found_file != ""
true_hu = d.noise_group.str.startswith("babble").map({True: "noisex:babble"})
txt = [f"clips {len(d)} | found (ncc >= {THR}): {int(d.found.sum())} ({d.found.mean():.1%})",
       f"PESQ noisy mean {d.pesq_noisy.mean():.4f} | after subtraction (not found -> noisy) mean {d.pesq_sub.mean():.4f} | found-only {d.pesq_sub[d.found].mean():.4f}",
       "by SNR: " + str(d.groupby("snr_db").pesq_sub.mean().round(3).to_dict())]
(OUT / "lookup_summary.txt").write_text("\n".join(txt), encoding="utf-8")
print("\n".join(txt))
