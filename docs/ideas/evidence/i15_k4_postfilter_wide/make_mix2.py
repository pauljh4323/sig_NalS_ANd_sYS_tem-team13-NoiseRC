"""Paired training mixtures for the Hu-A retraining experiment (I07 step 1): CTRL pool vs HU pool (= CTRL + Hu A, 30% of noise draws).

Per mixture i the generator draws clean, SNR, noise source and shifts from rng(SEED + i); the HU set differs from CTRL only in the
~30% of mixtures whose Hu draw u < P_HU: there the noise is a Hu A clip (random file, random circular offset) instead of the CTRL noise,
everything else (clean, SNR, shifts) is identical. So CTRL vs HU isolates the effect of Hu A noise.
  clean : 80% challenge train clean (1296 clips), 20% LibriSpeech train-clean-100 3 s crops of the 4 s clips (colab/external/cache_v2/speech_ext)
  CTRL noise : 50% challenge train noise (noisy - clean, 3 s) / 50% external pool (colab/external/cache_v3/noise_pool: esc50, musan,
               fsd50k train part, noisex 14 types without babble, demand train 9 sites). Babble, DEMAND eval sites, Hu B are never used.
  SNR : centre from {0,5,10,15} with the challenge weights (9.0/23.0/33.2/34.8%) + U(-2.5, 2.5); 20% of mixtures U(-5, 20).
  whole-clip power SNR; noisy = clean + noise, peak cap 0.99 (both scaled), int16.
env MIX_SEED (default 20261210). usage: python make_mix2.py <for_claude dir> <hu_A dir> <out dir> [n=4000]   -> out/mix_ctrl.npy, mix_hu.npy [n,2,48000] int16 (noisy, clean), mix_meta.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

FC, HUDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
import os
SEED, L = int(os.environ.get('MIX_SEED', 20261210)), 48000
P_HU, P_EXT_SPEECH, P_EXT_NOISE = 0.30, 0.20, 0.50
CENTRES, WEIGHTS = np.array([0, 5, 10, 15.0]), np.array([0.090, 0.230, 0.332, 0.348])
WEIGHTS = WEIGHTS / WEIGHTS.sum()
OUT.mkdir(parents=True, exist_ok=True)


def rd(p):
    x, sr = sf.read(str(p), dtype="int16")
    assert sr == 16000
    return x


tr = pd.read_csv(FC / "train" / "samples.csv", encoding="utf-8-sig")
clean_tr, noise_tr = [], []
for r in tr.itertuples():
    c, n = rd(FC / r.clean_path).astype(np.int32), rd(FC / r.noisy_path).astype(np.int32)
    clean_tr.append(c.astype(np.int16))
    noise_tr.append(np.clip(n - c, -32768, 32767).astype(np.int16))  # exact: noisy = clean + noise
clean_tr, noise_tr = np.stack(clean_tr), np.stack(noise_tr)
sp = np.load(FC / "colab/external/cache_v2/speech_ext_int16.npy", mmap_mode="r")  # (2164, 64000) LibriSpeech 4 s clips
nz_idx = pd.read_csv(FC / "colab/external/cache_v3/noise_pool_index.csv")
nz = np.load(FC / "colab/external/cache_v3/noise_pool_int16.npy", mmap_mode="r")
hu_files = sorted(HUDIR.glob("*.wav"))
hu = [rd(f).astype(np.float64) for f in hu_files]
print("train", clean_tr.shape, "speech_ext", sp.shape, "noise_pool", nz.shape, "hu_A", [f.name for f in hu_files], flush=True)
assert not any("babble_B" in f.name for f in hu_files)
assert "babble" not in " ".join(nz_idx.source.astype(str)).lower()


def crop(arr, start, length, rng):
    seg = np.asarray(arr[start:start + length], np.float64)
    if len(seg) >= L:
        o = rng.integers(0, len(seg) - L + 1)
        return seg[o:o + L]
    return np.tile(seg, int(np.ceil(L / len(seg))) + 1)[rng.integers(0, len(seg)):][:L]


def tile(x, rng):
    o = rng.integers(0, len(x))
    return np.tile(x, int(np.ceil((L + len(x)) / len(x))))[o:o + L]


def mix(clean, noise, snr):
    pc, pn = np.mean(clean ** 2), np.mean(noise ** 2) + 1e-12
    noise = noise * np.sqrt(pc / (pn * 10 ** (snr / 10)))
    noisy, cl = clean + noise, clean
    pk = max(np.abs(noisy).max(), np.abs(cl).max())
    if pk > 0.99 * 32768:
        s = 0.99 * 32768 / pk
        noisy, cl = noisy * s, cl * s
    q = lambda v: np.clip(np.round(v), -32768, 32767).astype(np.int16)  # noqa: E731
    return q(noisy), q(cl)


ctrl = np.zeros((N, 2, L), np.int16)
huset = np.zeros((N, 2, L), np.int16)
meta = []
for i in range(N):
    rng = np.random.default_rng(SEED + i)
    u_sp, u_nz, u_snr, u_hu = rng.random(4)
    if u_sp < P_EXT_SPEECH:
        k = rng.integers(0, len(sp))
        o = rng.integers(0, sp.shape[1] - L + 1)
        clean = np.asarray(sp[k, o:o + L], np.float64)
        csrc = "libri"
    else:
        clean = clean_tr[rng.integers(0, len(clean_tr))].astype(np.float64)
        csrc = "train"
    if u_snr < 0.20:
        snr = rng.uniform(-5, 20)
    else:
        snr = rng.choice(CENTRES, p=WEIGHTS) + rng.uniform(-2.5, 2.5)
    if u_nz < P_EXT_NOISE:
        k = rng.integers(0, len(nz_idx))
        noise = crop(nz, int(nz_idx["start"][k]), int(nz_idx["length"][k]), rng)
        nsrc = f"ext:{nz_idx['source'][k]}"
    else:
        k = rng.integers(0, len(noise_tr))
        noise = tile(noise_tr[k].astype(np.float64), rng)
        nsrc = f"train:{tr.noise_code[k]}"
    hk = rng.integers(0, len(hu))  # always drawn so the streams stay aligned
    hnoise = tile(hu[hk], rng)
    ctrl[i, 0], ctrl[i, 1] = mix(clean, noise, snr)
    if u_hu < P_HU:
        huset[i, 0], huset[i, 1] = mix(clean, hnoise, snr)
        hsrc = f"hu:{hu_files[hk].stem}"
    else:
        huset[i], hsrc = ctrl[i], nsrc
    meta.append(dict(idx=i, clean=csrc, snr_db=round(float(snr), 2), noise_ctrl=nsrc, noise_hu=hsrc, hu_replaced=bool(u_hu < P_HU)))
    if i % 500 == 0:
        print(i, flush=True)
np.save(OUT / "mix_ctrl.npy", ctrl)
np.save(OUT / "mix_hu.npy", huset)
m = pd.DataFrame(meta)
m.to_csv(OUT / "mix_meta.csv", index=False)
print("hu replaced", int(m.hu_replaced.sum()), "of", N, "| clean", m.clean.value_counts().to_dict(), flush=True)
print("DONE", flush=True)
