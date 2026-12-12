# TF-Locoformer (vendored, inference only)

- Code: https://github.com/merlresearch/tf-locoformer, commit 7a615460d347ff7334a13dbb831d16280da72cdc, Apache-2.0 (LICENSE.md).
- `separator.py` = `standalone/tflocoformer_separator.py`, unchanged.
- `__init__.py` = ours: loader and `enhance()` with the steps used to cache the outputs the K=4 post-filter was trained on
  (STFT 256/128 Hann, no input normalisation, the model output is the spectrum itself, no 16-bit quantisation).
- Weights: DNS checkpoint of the same repository (`egs2/dns_ins20/.../valid.loss.ave_5best.pth`), stored as
  `weights/tfloco_dns.pth`, sha256 6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666.
