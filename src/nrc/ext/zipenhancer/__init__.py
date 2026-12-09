"""ZipEnhancer (iic/speech_zipenhancer_ans_multiloss_16k_base), inference as the ModelScope 1.20.1 pipeline
ANSZipEnhancerPipeline + ZipenhancerDecorator.forward did for the cached outputs of scripts/gen/ext_infer.py:

  audio_norm (float64: scale to -25 dB RMS, then the RMS of the above-average-power samples to -25 dB), float32,
  zero-pad to 2 s if shorter (inputs > 10 s are cut into 2 s windows, stride 1.5 s, as the pipeline does);
  per window: norm = sqrt(L / sum x^2), compressed magnitude (^0.3) / phase STFT 400 / 100 / 400 Hann, ZipEnhancer,
  inverse, / norm; output[:n] * 32768 cast to int16 (truncation toward zero, as numpy astype). The output stays at the
  audio_norm level (the pipeline does not restore the input level). One change: the int16 cast is clipped to
  [-32768, 32767] first (astype would wrap around; no cached file had a sample out of range). quantize=False returns
  the float output.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .. import from_pcm16

# configuration.json "model" section of the ModelScope model
CONFIG = {
    "num_tsconformers": 4, "dense_channel": 64, "batch_first": True, "model_num_spks": 1,
    "former_conf": {"num_encoder_layers": [1, 1, 1, 1], "downsampling_factor": [1, 2, 2, 1],
                    "f_downsampling_factor": [1, 2, 2, 1], "encoder_dim": [64, 64, 64, 64], "pos_dim": 24,
                    "num_heads": 4, "query_head_dim": 12, "pos_head_dim": 4, "value_head_dim": 8,
                    "feedforward_dim": [256, 256, 256, 256], "cnn_module_kernel": 15, "causal": False,
                    "encoder_unmasked_dim": 64, "warmup_batches": 4000.0},
}
N_FFT, HOP, WIN, COMPRESS = 400, 100, 400, 0.3
SR = 16000
_MODELS: dict = {}


def load(path: str | os.PathLike):
    """ZipEnhancer with the state_dict at path (weights/zipenhancer.pt); cached per resolved path."""
    key = str(Path(path).resolve())
    if key not in _MODELS:
        import torch
        from .zipenhancer import AttrDict, ZipEnhancer
        if not Path(path).is_file():
            raise FileNotFoundError(f"ZipEnhancer weights not found: {path}")
        model = ZipEnhancer(AttrDict(CONFIG))
        model.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
        _MODELS[key] = model.eval()
    return _MODELS[key]


def audio_norm(x: np.ndarray) -> np.ndarray:
    """modelscope.utils.audio.audio_utils.audio_norm (unchanged)."""
    rms = (x ** 2).mean() ** 0.5
    scalar = 10 ** (-25 / 20) / rms
    x = x * scalar
    pow_x = x ** 2
    avg_pow_x = pow_x.mean()
    rmsx = pow_x[pow_x > avg_pow_x].mean() ** 0.5
    scalarx = 10 ** (-25 / 20) / rmsx
    x = x * scalarx
    return x


def _forward(model, wav):
    """ZipenhancerDecorator.forward: (1, L) float32 tensor -> (1, L') waveform."""
    import torch
    from .zipenhancer import mag_pha_istft, mag_pha_stft
    norm_factor = torch.sqrt(wav.shape[1] / torch.sum(wav ** 2.0))
    mag, pha, _ = mag_pha_stft(wav * norm_factor, N_FFT, HOP, WIN, compress_factor=COMPRESS, center=True)
    amp_g, pha_g, _, _, _ = model.forward(mag, pha)
    return mag_pha_istft(amp_g, pha_g, N_FFT, HOP, WIN, compress_factor=COMPRESS, center=True) / norm_factor


def enhance(x: np.ndarray, weights: str | os.PathLike, quantize: bool = True) -> np.ndarray:
    """x: 16 kHz mono float64 (not all zeros) -> enhanced waveform, same length, at the audio_norm level."""
    import torch
    model = load(weights)
    data = audio_norm(np.asarray(x, np.float64)).astype(np.float32)
    nd = data.reshape(1, -1)
    nsamples = nd.shape[1]
    window = SR * 2
    stride = int(window * 0.75)
    t = nsamples
    segment = t > window * 5
    if t < window:
        nd = np.concatenate([nd, np.zeros((1, window - t))], 1)
    elif segment:
        if t < window + stride:
            nd = np.concatenate([nd, np.zeros((1, window + stride - t))], 1)
        elif (t - window) % stride != 0:
            nd = np.concatenate([nd, np.zeros((1, ((t - window) // stride + 1) * stride + window - t))], 1)
    with torch.no_grad():  # as the pipeline (not inference_mode: SwooshL toggles requires_grad internally)
        nt = torch.from_numpy(np.float32(nd))
        t = nt.shape[1]
        if segment:
            out = np.zeros(t)
            give_up = (window - stride) // 2
            cur = 0
            while cur + window <= t:
                o = _forward(model, nt[:, cur:cur + window])[0].cpu().numpy()
                end = cur + window - give_up
                if cur == 0:
                    out[cur:end] = o[:-give_up]
                else:
                    out[cur + give_up:end] = o[give_up:-give_up]
                cur += stride
        else:
            out = _forward(model, nt)[0].cpu().numpy()
    y = np.asarray(out[:nsamples], np.float64)
    y = np.pad(y, (0, len(x) - y.size)) if y.size < len(x) else y[:len(x)]
    if not quantize:
        return y
    return from_pcm16(np.clip(np.nan_to_num(y * 32768), -32768, 32767).astype(np.int16))
