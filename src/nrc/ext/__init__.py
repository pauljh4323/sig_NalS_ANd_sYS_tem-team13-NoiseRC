"""Vendored third-party speech-enhancement models (inference only, plain PyTorch, no downloads).

  mpsenet      MP-SENet (Lu et al., 2023), github.com/yxlu-0102/MP-SENet @ 89932cf, MIT; weights g_best_dns
  zipenhancer  ZipEnhancer (Wang et al., 2025), modelscope 1.20.1 / iic/speech_zipenhancer_ans_multiloss_16k_base,
               Apache-2.0

Each sub-package holds the upstream module code (LICENSE, SOURCE.md list every change) and an enhance() that repeats the
inference steps used for the cached outputs of scripts/gen/ext_infer.py, including their 16-bit output quantisation.
Weights are plain state_dict files under weights/, loaded with torch.load(..., weights_only=True).
"""
from __future__ import annotations

import numpy as np


def from_pcm16(q: np.ndarray) -> np.ndarray:
    """int16 codes -> float64 exactly as soundfile reads a PCM_16 file (q / 32768)."""
    return q.astype(np.float64) / 32768.0
