"""P2 on a CUDA device, without touching the team repo: same steps as src/nrc/methods/p2_fusion.enhance, but the four
networks and their input tensors live on `device`. Used only for faster measurement (the submission stays CPU).

usage: python p2_gpu.py <repo> <results dir> <out dir> [n_files] [device]
  compares the GPU output with the cached CPU output (29_p2_v4) on the first n odd v4 clips of the clean-482 list:
  per-file PESQ after peak 0.9 -> int16 and as-is, prints mean/max |difference| and seconds per file.
"""
import sys
import time

import numpy as np

REPO, RES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 20
DEV = sys.argv[5] if len(sys.argv) > 5 else "cuda"
sys.path.insert(0, REPO)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from pesq import pesq  # noqa: E402

from src.nrc.ext import from_pcm16, mpsenet, zipenhancer  # noqa: E402
from src.nrc.ext.zipenhancer.zipenhancer import mag_pha_istft, mag_pha_stft  # noqa: E402
from src.nrc.methods import gru_mask  # noqa: E402
from src.nrc.models import postfilt  # noqa: E402

W = f"{REPO}/weights"
_POST = postfilt.load(f"{W}/post_p2.pt", DEV)
_MP = mpsenet.load(f"{W}/mpsenet_dns.pt").to(DEV)
_ZIP = zipenhancer.load(f"{W}/zipenhancer.pt").to(DEV)


def mp_gpu(x: np.ndarray) -> np.ndarray:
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


def zip_gpu(x: np.ndarray) -> np.ndarray:
    data = zipenhancer.audio_norm(x).astype(np.float32).reshape(1, -1)
    n = data.shape[1]
    if n < 32000:  # as zipenhancer.enhance: pad to 2 s (our clips are 3 s, single window)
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


def enhance_gpu(x: np.ndarray) -> np.ndarray:
    z = gru_mask.enhance(x, 16000, weights=f"{W}/gru_v8p2z11a.pt", device=DEV, level_norm=True,
                         level_mode="rms_norm", target_rms=0.079130)
    return postfilt.enhance(_POST, x, [z, mp_gpu(x), zip_gpu(x)], device=DEV)


def score(clean_i16: np.ndarray, y: np.ndarray, peak: float | None) -> float:
    if peak is not None:
        y = y * (peak / (np.abs(y).max() + 1e-12))
    pcm = np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16)
    return pesq(16000, clean_i16.astype(np.float64), pcm.astype(np.float64), "wb")


if __name__ == "__main__":
    arr = np.load(f"{RES}/12_ood_v4/ood_int16.npy")
    fl = pd.read_csv(f"{RES}/22_clean_subsets/clean_for_team_z10.csv")
    fl = fl[fl.set == "v4"].reset_index(drop=True)
    cl = fl.idx[fl.clean_for_team].values
    cpu = {}
    for s in range(4):
        for j, o in zip(np.load(f"{RES}/29_p2_v4/p2_idx{s}.npy"), np.load(f"{RES}/29_p2_v4/p2_out{s}.npy")):
            cpu[int(cl[j])] = o.astype(np.float64)
    odd = [int(i) for i in cl if i % 2 == 1][:N]
    gpu = {}
    enhance_gpu(arr[odd[0], 0].astype(np.float64) / 32768)  # warm-up (CUDA init, cudnn)
    t0 = time.perf_counter()
    for i in odd:
        gpu[i] = enhance_gpu(arr[i, 0].astype(np.float64) / 32768)
        if DEV == "cuda":
            torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / len(odd)
    rows = []
    for i in odd:
        c = arr[i, 1]
        rows.append(dict(v4_idx=i, cpu_asis=score(c, cpu[i], None), gpu_asis=score(c, gpu[i], None),
                         cpu_fix=score(c, cpu[i], 0.9), gpu_fix=score(c, gpu[i], 0.9),
                         wav_max_abs_diff=float(np.abs(cpu[i] - gpu[i]).max())))
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/gpu_vs_cpu_perclip.csv", index=False)
    print(f"device={DEV} torch={torch.__version__} gpu={torch.cuda.get_device_name(0) if DEV == 'cuda' else '-'} n={len(d)} sec/file={sec:.3f}")
    for a, b, name in (("cpu_asis", "gpu_asis", "as-is"), ("cpu_fix", "gpu_fix", "peak0.9")):
        diff = d[b] - d[a]
        print(f"{name}: cpu mean {d[a].mean():.4f} gpu mean {d[b].mean():.4f} mean diff {diff.mean():+.5f} max|diff| {diff.abs().max():.5f}")
    print("waveform max|cpu-gpu| over files: median %.2e max %.2e" % (d.wav_max_abs_diff.median(), d.wav_max_abs_diff.max()))
