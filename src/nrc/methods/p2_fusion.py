"""P2 (exp/r2-post, docs/exp_r2_post.md): z11a + MP-SENet DNS + ZipEnhancer -> learned per-bin fusion + PESQ post-filter.

  z = gru_mask(x) (gru_v8p2z11a, rms_norm, float), m = MP-SENet DNS(x), q = ZipEnhancer(x) (both 16-bit quantised as
  in the cached outputs the post-filter was trained / scored on), y = PostFilter(x, [z, m, q]) at z11a's output level.
Models are loaded once (module caches) and run on the CPU with torch.set_num_threads(min(4, cpu count)).

Fallback to the z11a output alone (y = z), with one line on stderr: an all-zero input (the pretrained models divide by
its RMS), an input longer than max_seconds (the time attention of MP-SENet grows with L^2: 10 s needs several GB; P2
was trained and scored on 3 s files only), or an exception / non-finite output in the pretrained or post-filter stages.
p2_ens (exp/r2-p3, docs/experiments/r2_p3.md; default off, configs/post/p2_ens.yaml): the same function with post_weights
= a list of post-filter checkpoints; their output complex STFTs are averaged (postfilt.enhance_ens). One path = P2.
TIMING accumulates wall seconds per stage (z11a, mpsenet, zip, post) and file counts for main.py --timing.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from ..io import REPO_ROOT, as_waveform
from . import gru_mask

TIMING: dict = {"files": 0, "fallback": 0, "z11a": 0.0, "mpsenet": 0.0, "zip": 0.0, "post": 0.0}
_POST: dict = {}


def _abs(path: str):
    from pathlib import Path
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p  # relative to the repo root, never the cwd


def _post(path: str):
    key = str(_abs(path).resolve())
    if key not in _POST:
        import torch
        from ..models import postfilt
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        if not _abs(path).is_file():
            raise FileNotFoundError(f"post-filter weights not found: {path}")
        _POST[key] = postfilt.load(_abs(path))
    return _POST[key]


def _paths(post_weights) -> list[str]:
    return [post_weights] if isinstance(post_weights, str) else list(post_weights)


def load_all(weights: str, post_weights, mpsenet_weights: str, zip_weights: str) -> None:
    """Load every model once (main.py calls this before the first file, so loading is not counted per file)."""
    from ..ext import mpsenet, zipenhancer
    gru_mask._model(weights, "cpu")
    for p in _paths(post_weights):
        _post(p)
    mpsenet.load(_abs(mpsenet_weights))
    zipenhancer.load(_abs(zip_weights))


def enhance(noisy, sr: int = 16000, weights: str = "weights/gru_v8p2z11a.pt", level_mode: str = "rms_norm",
            target_rms: float = 0.079130, post_weights: str | list = "weights/post_p2.pt",
            mpsenet_weights: str = "weights/mpsenet_dns.pt", zip_weights: str = "weights/zipenhancer.pt",
            quantize_ext: bool = True, max_seconds: float = 6.0):
    if sr != 16000:
        raise ValueError(f"p2_fusion expects 16 kHz input, got {sr}")
    from ..ext import mpsenet, zipenhancer
    from ..models import postfilt
    x = np.asarray(as_waveform(noisy), np.float64)
    t0 = time.perf_counter()
    z = gru_mask.enhance(x, sr, weights=weights, device="cpu", level_norm=True, level_mode=level_mode,
                         target_rms=target_rms)
    t1 = time.perf_counter()
    TIMING["files"] += 1
    TIMING["z11a"] += t1 - t0
    if not np.any(x) or x.size > max_seconds * sr:
        TIMING["fallback"] += 1
        print(f"p2_fusion: z11a only ({'all-zero input' if not np.any(x) else f'{x.size / sr:.1f} s > {max_seconds:g} s'})",
              file=sys.stderr)
        return z
    try:
        m = mpsenet.enhance(x, _abs(mpsenet_weights), quantize=quantize_ext)
        t2 = time.perf_counter()
        q = zipenhancer.enhance(x, _abs(zip_weights), quantize=quantize_ext)
        t3 = time.perf_counter()
        paths = _paths(post_weights)
        if len(paths) == 1:
            y = postfilt.enhance(_post(paths[0]), x, [z, m, q])
        else:  # p2_ens
            y = postfilt.enhance_ens([_post(p) for p in paths], x, [z, m, q])
        t4 = time.perf_counter()
        if not np.isfinite(y).all() or y.shape != z.shape:
            raise ValueError("non-finite or mis-shaped post-filter output")
    except Exception as exc:  # noqa: BLE001  # never lose a file: z11a output instead
        TIMING["fallback"] += 1
        print(f"p2_fusion: z11a only ({type(exc).__name__}: {exc})", file=sys.stderr)
        return z
    TIMING["mpsenet"] += t2 - t1
    TIMING["zip"] += t3 - t2
    TIMING["post"] += t4 - t3
    return y
