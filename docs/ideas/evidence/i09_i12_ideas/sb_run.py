
import time, numpy as np, torch
from speechbrain.inference.separation import SepformerSeparation as S
A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r")
m = S.from_hparams(source="speechbrain/sepformer-dns4-16k-enhancement", savedir="/content/ideas/sb_dns4", run_opts={"device": "cuda"})
out = np.zeros((400, 48000), np.float32); t0 = time.time()
for i in range(400):
    x = torch.from_numpy(A[i, 0].astype(np.float32) / 32768).unsqueeze(0).cuda()
    with torch.no_grad(): y = m.separate_batch(x)[0, :, 0].float().cpu().numpy()
    y = y[:48000] if len(y) >= 48000 else np.pad(y, (0, 48000 - len(y)))
    out[i] = y
    if i % 50 == 0: print(i, round(time.time() - t0), flush=True)
np.save("/content/ideas/cand_SepFormer_DNS4.npy", out); print("DONE", round(time.time() - t0), flush=True)
