"""MP-SENet DNS checkpoint (g_best_dns), inference as in scripts/gen/ext_infer.py load_mpsenet (= the repo's inference.py).

Steps: RMS normalisation of the float32 input (norm = sqrt(L / sum x^2)), compressed magnitude (^0.3) / phase STFT
400 / 100 / 400 Hann (center, reflect), MPNet, inverse, divided by norm; then ext_infer's 16-bit write: round(y * 32768),
the whole file scaled to peak 0.99 first if any sample would clip, clipped to int16. quantize=False returns the float.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .. import from_pcm16

# best_ckpt/config.json of the repo (only the fields the generator and the STFT use)
CONFIG = {"dense_channel": 64, "compress_factor": 0.3, "num_tsconformers": 4, "beta": 2.0,
          "sampling_rate": 16000, "n_fft": 400, "hop_size": 100, "win_size": 400}
_MODELS: dict = {}


class _AttrDict(dict):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.__dict__ = self


def load(path: str | os.PathLike):
    """MPNet with the state_dict at path (weights/mpsenet_dns.pt); cached per resolved path."""
    key = str(Path(path).resolve())
    if key not in _MODELS:
        import torch
        from .model import MPNet
        if not Path(path).is_file():
            raise FileNotFoundError(f"MP-SENet weights not found: {path}")
        model = MPNet(_AttrDict(CONFIG))
        model.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
        _MODELS[key] = model.eval()
    return _MODELS[key]


def quantize_like_ext_infer(y: np.ndarray) -> np.ndarray:
    """ext_infer.py 16-bit write (round, whole-file rescale to peak 0.99 if it would clip), read back as float64."""
    y = np.nan_to_num(np.asarray(y, np.float64))
    scaled = np.round(y * 32768.0)
    if np.any((scaled > 32767) | (scaled < -32768)):
        scaled = np.round(y * (0.99 / float(np.max(np.abs(y)))) * 32768.0)
    return from_pcm16(np.clip(scaled, -32768, 32767).astype(np.int16))


def enhance(x: np.ndarray, weights: str | os.PathLike, quantize: bool = True) -> np.ndarray:
    """x: 16 kHz mono float64 (not all zeros) -> enhanced waveform of the same length at the input level."""
    import torch
    h = CONFIG
    model = load(weights)
    win = torch.hann_window(h["win_size"])
    with torch.inference_mode():
        xt = torch.from_numpy(np.asarray(x, np.float64).astype(np.float32))
        norm = torch.sqrt(len(xt) / torch.sum(xt ** 2.0))
        s = torch.view_as_real(torch.stft((xt * norm).unsqueeze(0), h["n_fft"], hop_length=h["hop_size"],
                                          win_length=h["win_size"], window=win, center=True, pad_mode="reflect",
                                          normalized=False, return_complex=True))
        mag = torch.sqrt(s.pow(2).sum(-1) + 1e-9)
        pha = torch.atan2(s[..., 1] + 1e-10, s[..., 0] + 1e-5)
        amp_g, pha_g, _ = model(torch.pow(mag, h["compress_factor"]), pha)
        mag_g = torch.pow(amp_g, 1.0 / h["compress_factor"])
        com = torch.complex(mag_g * torch.cos(pha_g), mag_g * torch.sin(pha_g))
        y = torch.istft(com, h["n_fft"], hop_length=h["hop_size"], win_length=h["win_size"], window=win, center=True)
        y = (y / norm).squeeze().numpy().astype(np.float64)
    n = len(x)
    y = y[:n] if y.size >= n else np.pad(y, (0, n - y.size))
    return quantize_like_ext_infer(y) if quantize else y
