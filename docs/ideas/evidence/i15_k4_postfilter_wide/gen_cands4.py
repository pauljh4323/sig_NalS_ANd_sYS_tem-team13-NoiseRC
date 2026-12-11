"""Candidate outputs (z11a rms_norm, MP-SENet DNS int16, ZipEnhancer base int16) for the CTRL/HU mixtures on a CUDA device.
Same steps as p2_fusion.enhance (networks on GPU, see colab/results/32_hidden/p2_gpu.py). Mixtures that are identical in CTRL and HU
(hu_replaced == False) are computed once. Outputs (float32, local disk): out/cand_ctrl.npy, cand_hu.npy  [n, 3, 48000] (z, m, q),
unnormalised (the post-filter divides by rms(noisy) itself).  GPU is used only for training caches; scores come from CPU outputs.
K=4 cache: [n,4,48000] float32 (z11a, MP-SENet, ZipEnhancer, TF-Locoformer direct output), resumable.
usage: python gen_cands4.py <repo> <mix.npy> <out.npy>"""
import hashlib
import sys
import time

import numpy as np
import torch

REPO, MIX, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, '/content/ideas')
import os
sys.path.insert(0, REPO)
DEV = "cuda"
from src.nrc.ext import from_pcm16, mpsenet, zipenhancer  # noqa: E402
from src.nrc.ext.zipenhancer.zipenhancer import mag_pha_istft, mag_pha_stft  # noqa: E402
from src.nrc.methods import gru_mask  # noqa: E402

W = f"{REPO}/weights"
_MP = mpsenet.load(f"{W}/mpsenet_dns.pt").to(DEV)
_ZIP = zipenhancer.load(f"{W}/zipenhancer.pt").to(DEV)


def mp_gpu(x):
    h = mpsenet.CONFIG
    win = torch.hann_window(h["win_size"], device=DEV)
    with torch.inference_mode():
        xt = torch.from_numpy(x.astype(np.float32)).to(DEV)
        norm = torch.sqrt(len(xt) / torch.sum(xt ** 2.0))
        s = torch.view_as_real(torch.stft((xt * norm).unsqueeze(0), h["n_fft"], hop_length=h["hop_size"],
                                          win_length=h["win_size"], window=win, center=True, pad_mode="reflect",
                                          normalized=False, return_complex=True))
        mag = torch.sqrt(s.pow(2).sum(-1) + 1e-9)
        pha = torch.atan2(s[..., 1] + 1e-10, s[..., 0] + 1e-5)
        amp_g, pha_g, _ = _MP(torch.pow(mag, h["compress_factor"]), pha)
        mag_g = torch.pow(amp_g, 1.0 / h["compress_factor"])
        com = torch.complex(mag_g * torch.cos(pha_g), mag_g * torch.sin(pha_g))
        y = torch.istft(com, h["n_fft"], hop_length=h["hop_size"], win_length=h["win_size"], window=win, center=True)
        y = (y / norm).squeeze().cpu().numpy().astype(np.float64)
    n = len(x)
    y = y[:n] if y.size >= n else np.pad(y, (0, n - y.size))
    return mpsenet.quantize_like_ext_infer(y)


def zip_gpu(x):
    data = zipenhancer.audio_norm(x).astype(np.float32).reshape(1, -1)
    n = data.shape[1]
    if n < 32000:
        data = np.concatenate([data, np.zeros((1, 32000 - n))], 1)
    with torch.no_grad():
        nt = torch.from_numpy(np.float32(data)).to(DEV)
        norm = torch.sqrt(nt.shape[1] / torch.sum(nt ** 2.0))
        mag, pha, _ = mag_pha_stft(nt * norm, zipenhancer.N_FFT, zipenhancer.HOP, zipenhancer.WIN,
                                   compress_factor=zipenhancer.COMPRESS, center=True)
        amp_g, pha_g, _, _, _ = _ZIP.forward(mag, pha)
        o = mag_pha_istft(amp_g, pha_g, zipenhancer.N_FFT, zipenhancer.HOP, zipenhancer.WIN,
                          compress_factor=zipenhancer.COMPRESS, center=True) / norm
        out = o[0].cpu().numpy()
    y = np.asarray(out[:n], np.float64)
    return from_pcm16(np.clip(np.nan_to_num(y * 32768), -32768, 32767).astype(np.int16))


def cands(x):
    z = gru_mask.enhance(x, 16000, weights=f"{W}/gru_v8p2z11a.pt", device=DEV, level_norm=True, level_mode="rms_norm",
                         target_rms=0.079130)
    return np.stack([z, mp_gpu(x), zip_gpu(x)]).astype(np.float32)



import tf_run  # noqa: E402  (TF-Locoformer on cuda)


def tf_gpu(x):
    xt = torch.from_numpy(x.astype(np.float32)).to(DEV)[None]
    with torch.no_grad():
        X = torch.stft(xt, 256, 128, window=tf_run.win, return_complex=True)
        Y = tf_run.m(X.transpose(1, 2))[:, 0].transpose(1, 2)
        return torch.istft(Y, 256, 128, window=tf_run.win, length=xt.shape[-1])[0].float().cpu().numpy()


if __name__ == "__main__":
    mix = np.load(MIX, mmap_mode="r")
    n = len(mix)
    prog = OUT + ".progress"
    start = int(open(prog).read()) if os.path.exists(prog) and os.path.exists(OUT) else 0
    out = np.lib.format.open_memmap(OUT, mode="r+" if start else "w+", dtype=np.float32, shape=(n, 4, 48000))
    t0 = time.time()
    for i in range(start, n):
        x = mix[i, 0].astype(np.float64) / 32768
        out[i, :3] = cands(x)
        out[i, 3] = tf_gpu(x)
        if i % 100 == 99 or i == n - 1:
            out.flush()
            open(prog, "w").write(str(i + 1))
            print(i + 1, n, round(time.time() - t0), flush=True)
    print("DONE", round(time.time() - t0), flush=True)
