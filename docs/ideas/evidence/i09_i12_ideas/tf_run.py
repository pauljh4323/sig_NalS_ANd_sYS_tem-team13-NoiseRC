
import sys, time, numpy as np, torch
sys.path.insert(0, "/content/tf-locoformer")
from standalone.tflocoformer_separator import TFLocoformerSeparator
from pesq import pesq
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = TFLocoformerSeparator(num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft", n_heads=4,
                          flash_attention=False, ffn_type=["swiglu_conv1d", "swiglu_conv1d"], ffn_hidden_dim=[384, 384],
                          conv1d_kernel=4, conv1d_shift=1, dropout=0.0, eps=1e-5)
sd = torch.load("/content/tfloco_dns.pth", map_location="cpu")
sd = {".".join(k.split(".")[1:]): v for k, v in sd.items()}
print(m.load_state_dict(sd, strict=True)); m = m.to(dev).eval()
win = torch.hann_window(256, device=dev)
def run(x, mode, norm):
    xt = torch.from_numpy(x.astype(np.float32)).to(dev)[None]
    s = xt.std(-1, keepdim=True) if norm else torch.ones_like(xt[:, :1])
    X = torch.stft(xt / s, 256, 128, window=win, return_complex=True)         # [B,F,T]
    with torch.no_grad():
        Y = m(X.transpose(1, 2))[:, 0].transpose(1, 2)                      # [B,F,T]
        if mode == "mask": Y = Y * X
    y = torch.istft(Y, 256, 128, window=win, length=xt.shape[-1]) * s
    return y[0].float().cpu().numpy()
if __name__ == "__main__":
    A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r"); base = []
    res = {}
    for mode in ("direct", "mask"):
        for norm in (True, False):
            sc = []
            for i in range(0, 400, 17):
                x = A[i, 0].astype(np.float64) / 32768; y = run(x, mode, norm); y = y * (0.9 / (np.abs(y).max() + 1e-12))
                sc.append(pesq(16000, A[i, 1].astype(np.float64), np.clip(np.round(y * 32768), -32768, 32767), "wb"))
            print(mode, "norm" if norm else "nonorm", round(float(np.mean(sc)), 3), "n", len(sc), flush=True)
    t0 = time.time(); run(A[0, 0].astype(np.float64) / 32768, "direct", True); torch.cuda.synchronize(); print("gpu s/clip", round(time.time() - t0, 3))
