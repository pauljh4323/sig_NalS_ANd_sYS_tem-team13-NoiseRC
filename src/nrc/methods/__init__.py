"""Method registry. Every method maps (noisy waveform, sample rate) -> enhanced waveform.

Clean audio is never passed to a method.
"""
from __future__ import annotations

import functools
import inspect

from . import gru_mask, p2_fusion

_REGISTRY = {
    "gru_mask": gru_mask.enhance,  # round 2 (DL); torch is imported lazily on first call
    "p2_fusion": p2_fusion.enhance,  # round 2: z11a + MP-SENet DNS + ZipEnhancer + post-filter (torch lazily)
    "p2_ens": p2_fusion.enhance,  # exp/r2-p3: same, post_weights = list, complex-STFT mean of the post-filters (default off)
}


def available() -> list[str]:
    return sorted(_REGISTRY)


def get_method(name: str, **params):
    """Return callable f(noisy, sr) with params bound; rejects unknown params."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown method {name!r}; available: {available()}")
    fn = _REGISTRY[name]
    accepted = set(inspect.signature(fn).parameters) - {"noisy", "sr"}
    unknown = set(params) - accepted
    if unknown:
        raise TypeError(f"Unknown params for {name!r}: {sorted(unknown)}")
    bound = functools.partial(fn, **params)

    def method(x, sr=16000):
        return bound(x, sr=sr)

    method.__name__ = name
    return method
