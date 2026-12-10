
import os, sys, time, numpy as np, torch
torch.set_num_threads(2)
sys.path.insert(0, "/content/cvpkg"); sys.path.insert(0, "/content/team_p2")
A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r"); X = [A[i, 0].astype(np.float64) / 32768 for i in range(0, 50, 10)]
def bench(name, f):
    f(X[0]); t = time.time()
    for x in X: f(x)
    print(name, round((time.time() - t) / len(X), 2), "s/clip (3 s, 2 threads, CPU)", flush=True)
from src.nrc.methods import gru_mask
from src.nrc.ext import mpsenet, zipenhancer
W = "/content/team_p2/weights"; mpsenet.load(f"{W}/mpsenet_dns.pt"); zipenhancer.load(f"{W}/zipenhancer.pt")
bench("z11a", lambda x: gru_mask.enhance(x, 16000, weights=f"{W}/gru_v8p2z11a.pt", device="cpu", level_norm=True, level_mode="rms_norm", target_rms=0.079130))
bench("MP-SENet DNS", lambda x: mpsenet.enhance(x, f"{W}/mpsenet_dns.pt", quantize=True))
bench("ZipEnhancer", lambda x: zipenhancer.enhance(x, f"{W}/zipenhancer.pt", quantize=True))
import soundfile as sf
from clearvoice import ClearVoice
for nm in ("MossFormerGAN_SE_16K", "FRCRN_SE_16K", "MossFormer2_SE_48K"):
    cv = ClearVoice(task="speech_enhancement", model_names=[nm])
    bench(nm, lambda x: cv(input_path="/content/ideas/wav_noisy/000.wav", online_write=False))
import dpdfnet
bench("DPDFNet8", lambda x: dpdfnet.enhance(x.astype(np.float32), 16000, model="dpdfnet8"))
from speechbrain.inference.separation import SepformerSeparation as S
m = S.from_hparams(source="speechbrain/sepformer-dns4-16k-enhancement", savedir="/content/ideas/sb_dns4", run_opts={"device": "cpu"})
bench("SepFormer DNS4", lambda x: m.separate_batch(torch.from_numpy(x.astype(np.float32))[None]))
sys.path.insert(0, "/content/ideas")
import tf_run
tf_run.m = tf_run.m.cpu(); tf_run.win = tf_run.win.cpu(); tf_run.dev = "cpu"
def tfc(x):
    xt = torch.from_numpy(x.astype(np.float32))[None]; X_ = torch.stft(xt, 256, 128, window=tf_run.win, return_complex=True)
    with torch.no_grad(): Y = tf_run.m(X_.transpose(1, 2))[:, 0].transpose(1, 2)
    return torch.istft(Y, 256, 128, window=tf_run.win, length=xt.shape[-1])
bench("TF-Locoformer DNS", tfc)
