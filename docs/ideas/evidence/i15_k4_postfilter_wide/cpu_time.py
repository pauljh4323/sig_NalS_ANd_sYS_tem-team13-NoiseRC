"""Quiet-CPU per-file inference times (4 threads, 3 s clip, v5hu clips): post-filters (ch 48 / ch 64) and 5th-candidate models."""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.set_num_threads(4)
sys.path.insert(0, "/content/team_p2"); sys.path.insert(0, "/content/ug"); sys.path.insert(0, "/content/cvpkg"); sys.path.insert(0, "/content/ideas")
A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r"); C = np.load("/content/v5/v5hu_cands4.npy", mmap_mode="r")
def timeit(f, n, warm=1):
    for i in range(warm): f(i)
    t0 = time.time()
    for i in range(warm, warm + n): f(i)
    return round((time.time() - t0) / n, 3)
from src.nrc.models import postfilt
for tag, ck in (("postfilter ch48 K=4", "/content/k4n/ck_a/step3000.pt"), ("postfilter ch64 K=4", "/content/k4n/ck_b/step5000.pt")):
    m = postfilt.load(ck)
    print(tag, "s/file", timeit(lambda i: postfilt.enhance(m, np.asarray(A[i, 0], np.float64) / 32768, [np.asarray(C[i, k], np.float64) for k in range(4)]), 20), flush=True)
import urgent_adapter as U
net = U.load("/content/ug/external/urgent25/valid.loss.ave_5best.pth", "cpu")
print("TF-GridNetV3 (URGENT25) s/file", timeit(lambda i: U.enhance(net, np.asarray(A[i, 0], np.float64) / 32768, "cpu"), 6), flush=True)
import tf_run
tf_run.m.to("cpu"); win = torch.hann_window(256)
def tf(i):
    x = torch.from_numpy(np.asarray(A[i, 0], np.float32) / 32768)[None]
    with torch.no_grad():
        X = torch.stft(x, 256, 128, window=win, return_complex=True); Y = tf_run.m(X.transpose(1, 2))[:, 0].transpose(1, 2)
        return torch.istft(Y, 256, 128, window=win, length=x.shape[-1])
print("TF-Locoformer s/file", timeit(tf, 5), flush=True)
import soundfile as sf
from clearvoice import ClearVoice
os.makedirs("/content/cvw/t", exist_ok=True)
for name in ("FRCRN_SE_16K", "MossFormerGAN_SE_16K"):
    cv = ClearVoice(task="speech_enhancement", model_names=[name])
    def f(i):
        sf.write("/content/cvw/t/x.wav", A[i, 0], 16000, subtype="PCM_16"); return cv(input_path="/content/cvw/t/x.wav", online_write=False)
    print(name, "s/file", timeit(f, 4), flush=True)
print("DONE")
