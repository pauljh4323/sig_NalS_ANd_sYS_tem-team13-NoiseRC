"""exp/r2-post: PESQ-trained post-filter on top of z11a (P1) or on a learned fusion of K candidate outputs (P2).

Own design after the idea of team 10 (docs/scouting_2026-12-07.md; their code has no licence, nothing copied):
  x and the candidates o_k (k = 0 is z11a) are divided by rms(x) (level invariance); STFT 512 / 128 Hann (center).
  Each candidate is LS-gain matched onto the noisy input on STFT magnitudes, a_k = sum |O_k||X| / sum |O_k|^2 (not on
  waveforms: z11a's output is phase-decorrelated from the clean, median waveform corr 0.14 on G_unseen3_dev vs 0.97 for
  MP-SENet DNS / ZipEnhancer, so a waveform LS gain puts it at ~0.19 x the clean level and is negative on 2 of 328 files).
  Features: log(|X| + 1e-4), log(|A_k O_k| + 1e-4) (K + 1 channels), their per-file time means (K + 1 channels) and a
  learned per-frequency position channel. Body: dilated 3x3 Conv2d stack with PReLU and residual adds.
  Head (1x1 conv, zero-initialised): channel 0 = gain logit g, gain = 2 sigmoid(g) in [0, 2]; for K > 1 also K fusion
  logits w_k (bias init (fuse_bias, 0, ..., 0)): S = sum_k softmax(w)_k A_k O_k (complex, per bin).
  Output Y = gain * S, iSTFT; finally scaled back by rms(x) / a_0, i.e. to z11a's own output level (at init with K = 1
  the output equals z11a up to the STFT round trip), then the same peak cap as gru_mask (0.99).
Training (scripts/train_post.py) works in the normalised domain and calls forward_norm().
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_FFT, HOP = 512, 128
EPS_LOG = 1e-4
OUT_PEAK = 0.99
RMS_EPS = 1e-6


class PostFilter(nn.Module):
    def __init__(self, k: int = 1, ch: int = 48,
                 dils=((1, 1), (2, 1), (4, 2), (8, 2), (16, 4), (1, 1), (2, 2), (4, 1)), fuse_bias: float = 3.0):
        super().__init__()
        self.k, self.ch, self.dils = int(k), int(ch), tuple(tuple(d) for d in dils)
        cin = 2 * (self.k + 1) + 1
        self.fpos = nn.Parameter(torch.zeros(1, 1, N_FFT // 2 + 1, 1))
        self.inp = nn.Conv2d(cin, ch, 3, padding=1)
        self.act0 = nn.PReLU(ch)
        self.convs = nn.ModuleList(nn.Conv2d(ch, ch, 3, padding=(df, dt), dilation=(df, dt)) for dt, df in self.dils)
        self.acts = nn.ModuleList(nn.PReLU(ch) for _ in self.dils)
        nout = 1 + (self.k if self.k > 1 else 0)
        self.head = nn.Conv2d(ch, nout, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if self.k > 1:
            with torch.no_grad():
                self.head.bias[1] = float(fuse_bias)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    def config(self) -> dict:
        return {"k": self.k, "ch": self.ch, "dils": [list(d) for d in self.dils]}

    def stft(self, w: torch.Tensor) -> torch.Tensor:
        return torch.stft(w, N_FFT, HOP, window=self.window.to(w.dtype), return_complex=True)

    def forward_norm(self, xn: torch.Tensor, on: torch.Tensor):
        """xn: (B, L) noisy / rms(noisy); on: (B, K, L) candidates / rms(noisy) (not gain matched).
        Returns (waveform (B, L), gain (B, F, T), fusion weights (B, K, F, T) or None, LS gains a (B, K))."""
        b, k, n = on.shape
        if k != self.k:
            raise ValueError(f"PostFilter built for K = {self.k}, got {k} candidates")
        X = self.stft(xn)
        O = self.stft(on.reshape(b * k, n)).reshape(b, k, *X.shape[-2:])
        with torch.no_grad():
            om = O.abs()
            a = (om * X.abs()[:, None]).sum((-2, -1)) / om.pow(2).sum((-2, -1)).clamp_min(1e-12)
        O = O * a[..., None, None]
        mags = torch.cat([X.abs()[:, None], O.abs()], 1)
        F = torch.log(mags + EPS_LOG)
        feats = torch.cat([F, F.mean(-1, keepdim=True).expand_as(F),
                           self.fpos.expand(b, 1, F.shape[2], F.shape[3])], 1)
        h = self.act0(self.inp(feats))
        for conv, act in zip(self.convs, self.acts):
            h = h + act(conv(h))
        out = self.head(h)
        gain = 2.0 * torch.sigmoid(out[:, 0])
        if self.k > 1:
            wts = torch.softmax(out[:, 1:], 1)
            S = (wts * O).sum(1)
        else:
            wts, S = None, O[:, 0]
        y = torch.istft(gain * S, N_FFT, HOP, window=self.window.to(xn.dtype), length=n)
        return y, gain, wts, a


def prepare(x: np.ndarray, cands) -> tuple[np.ndarray, np.ndarray, float]:
    """(xn (L,), on (K, L), rms(x)) in float64; cands[0] must be z11a's output."""
    x = np.asarray(x, np.float64)
    r = max(float(np.sqrt(np.mean(x ** 2))), RMS_EPS)
    return x / r, np.stack([np.asarray(o, np.float64) for o in cands]) / r, r


@torch.inference_mode()
def enhance(model: PostFilter, x: np.ndarray, cands, device: str = "cpu") -> np.ndarray:
    """Inference for one file: x noisy (L,), cands list of K outputs (z11a first) -> waveform at z11a's level."""
    xn, on, r = prepare(x, cands)
    if not np.any(on[0]):
        return np.asarray(cands[0], np.float64)
    y, _, _, a = model.forward_norm(torch.from_numpy(xn.astype(np.float32))[None].to(device),
                                    torch.from_numpy(on.astype(np.float32))[None].to(device))
    y = y[0].double().cpu().numpy() * (r / float(a[0, 0]))
    y = np.nan_to_num(y)
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    return y * (OUT_PEAK / pk) if pk > OUT_PEAK else y


def save(model: PostFilter, path, extra: dict | None = None) -> None:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": model.config(), "state": sd, "extra": extra or {}}, str(path))


def load(path, device: str = "cpu") -> PostFilter:
    ck = torch.load(str(path), map_location=device, weights_only=True)
    c = ck["config"]
    m = PostFilter(k=c["k"], ch=c["ch"], dils=c["dils"])
    m.load_state_dict(ck["state"])
    return m.to(device).eval()
