"""TF-Locoformer DNS (MERL, Apache-2.0): inference only, the fourth candidate of the K=4 post-filter."""
from __future__ import annotations

import numpy as np
import torch

from .separator import TFLocoformerSeparator

N_FFT, HOP = 256, 128
_MODELS: dict = {}


def load(path):
    key = str(path)
    if key not in _MODELS:
        model = TFLocoformerSeparator(
            num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft", n_heads=4,
            flash_attention=False, ffn_type=["swiglu_conv1d", "swiglu_conv1d"], ffn_hidden_dim=[384, 384],
            conv1d_kernel=4, conv1d_shift=1, dropout=0.0, eps=1e-5)
        state = torch.load(key, map_location="cpu", weights_only=True)
        model.load_state_dict({".".join(k.split(".")[1:]): v for k, v in state.items()}, strict=True)
        _MODELS[key] = model.eval()
    return _MODELS[key]


@torch.inference_mode()
def enhance(x: np.ndarray, path) -> np.ndarray:
    model = load(path)
    xt = torch.from_numpy(np.asarray(x, np.float32))[None]
    window = torch.hann_window(N_FFT)
    spec = torch.stft(xt, N_FFT, HOP, window=window, return_complex=True)
    out = model(spec.transpose(1, 2))[:, 0].transpose(1, 2)
    y = torch.istft(out, N_FFT, HOP, window=window, length=xt.shape[-1])
    return y[0].double().numpy()
