"""URGENT 2025 TF-GridNetV3 (kohei0209/tfgridnet_urgent25, CC-BY-4.0) 추론 어댑터. ESPnet 전체 없이 분리기 소스 한 파일만 쓴다.

- external/urgent25/tfgridnetv3_separator.py : ESPnet(URGENT 2025 포크, Apache-2.0)의 원본 파일 그대로
- 같은 폴더 config.yaml, 체크포인트 valid.loss.ave_5best.pth(34 MB, Drive에 보관)
- ESPnet 의존 3개(is_complex, new_complex_like, get_layer)는 아래 대체 모듈로 등록
- 입출력: 16 kHz 모노. STFT 512/256(원 설정 n_fft 256, hop 128을 default_fs 8 kHz 기준 16 kHz로 환산),
  입력을 표준편차로 나눠 넣고 출력에 곱함(normalize_variance_per_ch)
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).parent / "external" / "urgent25"
_FS, _DEFAULT_FS = 16000, 8000


def _register_stubs():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    layer = lambda name: next(getattr(torch.nn, n) for n in dir(torch.nn) if n.lower() == name.lower())
    for n in ("espnet2", "espnet2.enh", "espnet2.enh.layers", "espnet2.enh.separator", "espnet2.torch_utils"):
        mod(n)
    mod("espnet2.enh.layers.complex_utils", is_complex=torch.is_complex,
        new_complex_like=lambda ref, parts: torch.complex(*parts))
    mod("espnet2.enh.separator.abs_separator", AbsSeparator=torch.nn.Module)
    mod("espnet2.torch_utils.get_layer_from_string", get_layer=layer)


def load(path, device):
    _register_stubs()
    sys.path.insert(0, str(HERE))
    from tfgridnetv3_separator import TFGridNetV3
    conf = yaml.safe_load(open(HERE / "config.yaml"))
    assert conf["separator"] == "tfgridnetv3" and conf["encoder_conf"]["default_fs"] == _DEFAULT_FS
    net = TFGridNetV3(1, **conf["separator_conf"])
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k[len("separator."):]: v for k, v in sd.items() if k.startswith("separator.")}
    net.load_state_dict(sd, strict=True)                       # 키가 하나라도 안 맞으면 즉시 실패
    scale = _FS // _DEFAULT_FS
    net.n_fft, net.hop = conf["encoder_conf"]["n_fft"] * scale, conf["encoder_conf"]["hop_length"] * scale
    return net.to(device).eval()


@torch.no_grad()
def enhance(net, wav, device):
    """wav: float np [T] (16 kHz) -> float np [T]"""
    x = torch.from_numpy(wav.astype(np.float32)).to(device)[None]
    std = torch.std(x, dim=1, keepdim=True).clamp(min=1e-8)
    window = torch.hann_window(net.n_fft, device=device)
    spec = torch.stft(x / std, net.n_fft, net.hop, net.n_fft, window, center=True, pad_mode="reflect",
                      normalized=False, onesided=True, return_complex=True)             # [1, F, T]
    out = net(spec.transpose(1, 2), torch.tensor([spec.shape[-1]], device=device))[0][0]  # [1, T, F] complex
    y = torch.istft(out.transpose(1, 2), net.n_fft, net.hop, net.n_fft, window, center=True, normalized=False,
                    onesided=True, length=x.shape[1])
    return (y * std).squeeze(0).float().cpu().numpy()
