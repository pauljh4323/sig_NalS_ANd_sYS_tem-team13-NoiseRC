# MP-SENet (vendored, inference only)

- Paper: Y.-X. Lu, Y. Ai, Z.-H. Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and
  Phase Spectra", Interspeech 2023 (extended version: arXiv:2308.08926).
- Code: https://github.com/yxlu-0102/MP-SENet, commit 89932cf ("Update README.md"), MIT licence (LICENSE in this folder,
  copied unchanged from the repo).
- Weights: `best_ckpt/g_best_dns` of the same commit (trained by the authors on DNS Challenge data), key `generator`,
  stored unchanged as a plain state_dict in `weights/mpsenet_dns.pt` by `scripts/convert_ext_weights.py`
  (247 tensors, 2,263,372 parameters, every tensor bit-identical to the source; loaded with `weights_only=True`).

## Files and changes
| file | upstream | change |
|---|---|---|
| `model.py` | `models/model.py` | `from models.transformer import` -> `from .transformer import`; `LearnableSigmoid2d` copied in from `utils.py` (unchanged; `utils.py` imports matplotlib); `pesq`, `joblib`, `numpy` imports and the training-only `phase_losses`, `anti_wrapping_function`, `pesq_score`, `eval_pesq` removed. Classes unchanged. |
| `transformer.py` | `models/transformer.py` | unchanged (header comment only) |
| `__init__.py` | own | loader + `enhance()`: the steps of the repo's `inference.py` as used by `scripts/gen/ext_infer.py` (`load_mpsenet`), plus ext_infer's 16-bit output quantisation |

Not vendored: `models/conformer.py` (einops; not used by `MPNet`), `models/discriminator.py`, training code.
