# ZipEnhancer (vendored, inference only)

- Paper: H. Wang, B. Tian, "ZipEnhancer: Dual-Path Down-Up Sampling-based Zipformer for Monaural Speech Enhancement",
  ICASSP 2025 (arXiv:2501.05183).
- Code: ModelScope library `modelscope==1.20.1` (pip; https://github.com/modelscope/modelscope), files
  `modelscope/models/audio/ans/zipenhancer.py` and `modelscope/models/audio/ans/zipenhancer_layers/*.py`, Apache License 2.0
  (LICENSE in this folder = the Apache-2.0 text). `scaling.py` and `zipformer.py` carry the upstream notices
  "Copyright 2022-2023 Xiaomi Corp." (k2-fsa/icefall Zipformer, Apache-2.0) and "Copyright (c) 2024 Alibaba, Inc.", kept.
- Weights: ModelScope model `iic/speech_zipenhancer_ans_multiloss_16k_base`, `pytorch_model.bin`, key `generator`,
  stored unchanged as a plain state_dict in `weights/zipenhancer.pt` by `scripts/convert_ext_weights.py`
  (453 tensors, every tensor bit-identical to the source; loaded with `weights_only=True`). Model config from the
  model's `configuration.json` (`CONFIG` in `__init__.py`).

## Files and changes
| file | upstream | change |
|---|---|---|
| `zipenhancer.py` | `ans/zipenhancer.py` | modelscope imports and the `ZipenhancerDecorator` wrapper (registry, `TorchModel`, checkpoint loading) removed; its `forward` is in `__init__.py` (`_forward`, same operations). `ZipEnhancer`, `AttrDict`, `mag_pha_stft`, `mag_pha_istft` unchanged; imports made package-relative. |
| `scaling.py` | `zipenhancer_layers/scaling.py` | unused `from torch.cuda.amp import custom_bwd, custom_fwd` removed; 3 x `torch.cuda.amp.autocast(enabled=False)` (deprecated) -> `_no_autocast()`, a null context unless autocast is enabled (never in CPU inference). |
| `generator.py`, `zipenhancer_layer.py`, `zipformer.py` | `zipenhancer_layers/*` | unchanged (header comment only) |
| `__init__.py` | own | loader + `enhance()`: the steps of `ANSZipEnhancerPipeline` (`audio_norm`, 2 s padding, > 10 s windowing, int16 output) and `ZipenhancerDecorator.forward`. One change: the int16 cast is clipped first (the pipeline's `astype(np.int16)` wraps around on overflow; no cached file overflowed). |

Not used at inference: modelscope, datasets, pyarrow, librosa (the pipeline resamples with librosa only for non-16 kHz
input; main.py resamples to 16 kHz with scipy before any model).
