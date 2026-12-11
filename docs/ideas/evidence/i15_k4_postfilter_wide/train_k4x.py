"""Continue the K=4 post-filter (z11a, MP-SENet, ZipEnhancer, TF-Locoformer) from an existing K=4 checkpoint on a larger cache.
Optionally widen it to CH channels (function-preserving transplant: old weights copied, new input columns / head columns zero).
Loss, optimiser and schedule as train_k4.py (PESQ loss, Adam 1e-4 -> 1e-5 cosine over STEPS, batch 8). Cache rows are read from memmaps.
usage: python train_k4x.py <repo> <mix.npy> <cand4.npy> <init.pt> <out dir> <steps>     env SEED (2), NUSE (all rows), CH (init's), EVERY (500)"""
import math, os, sys, time
import numpy as np, torch
REPO, MIX, CAND, INIT, OUT, STEPS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
SEED, BATCH, LR0, LR1 = int(os.environ.get("SEED", 2)), 8, 1e-4, 1e-5
EVERY = int(os.environ.get("EVERY", 500))
sys.path.insert(0, REPO)
from torch_pesq import PesqLoss
from src.nrc.models import postfilt
dev = "cuda"; torch.manual_seed(SEED); np.random.seed(SEED)
old = postfilt.load(INIT)
CH = int(os.environ.get("CH", old.ch))
model = postfilt.PostFilter(k=old.k, ch=CH, dils=old.dils)
if CH == old.ch:
    model.load_state_dict(old.state_dict())
else:
    sd, so = model.state_dict(), old.state_dict()
    for k_, v in so.items():
        t = sd[k_]
        if t.shape == v.shape:
            sd[k_] = v.clone()
        elif v.dim() == 4:                       # conv weight [out, in, kh, kw]
            t[:, v.shape[1]:] = 0 if k_ != "inp.weight" else t[:, v.shape[1]:]
            t[:v.shape[0], :v.shape[1]] = v
        else:                                    # bias / PReLU
            t[:v.shape[0]] = v
    model.load_state_dict(sd)
mix = np.load(MIX, mmap_mode="r"); cand = np.load(CAND, mmap_mode="r")
n = int(os.environ.get("NUSE", len(mix))); assert n <= len(mix) and len(cand) >= n
with torch.no_grad():   # the transplant must not change the function
    ix = np.arange(0, 64, 8); x = torch.from_numpy(np.asarray(mix[ix, 0], np.float32) / 32768); o = torch.from_numpy(np.asarray(cand[ix]))
    r = x.pow(2).mean(-1, keepdim=True).sqrt()
    d = (model.forward_norm(x / r, o / r[:, None])[0] - old.forward_norm(x / r, o / r[:, None])[0]).abs().max() / x.pow(2).mean().sqrt()
    print("start check max|new-old| / rms(x) =", float(d), "ch", CH, "n", n, flush=True)
model = model.to(dev).train(); postfilt.save(model, f"{OUT}/step0000.pt")
opt = torch.optim.Adam(model.parameters(), lr=LR0); pesq_loss = PesqLoss(1.0, sample_rate=16000).to(dev)
rng = np.random.default_rng(SEED); perm, pos = rng.permutation(n), 0; t0, run = time.time(), []
lvl = lambda w_, rms=0.1: w_ / (w_.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8) * rms
for step in range(1, STEPS + 1):
    if pos + BATCH > n: perm, pos = rng.permutation(n), 0
    ix = np.sort(perm[pos:pos + BATCH]); pos += BATCH
    x = torch.from_numpy(np.asarray(mix[ix, 0], np.float32) / 32768).to(dev)
    c = torch.from_numpy(np.asarray(mix[ix, 1], np.float32) / 32768).to(dev)
    o = torch.from_numpy(np.asarray(cand[ix])).to(dev)
    r = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(postfilt.RMS_EPS)
    y, _, wts, a = model.forward_norm(x / r, o / r[:, None]); y = y / a[:, :1]
    loss = pesq_loss(lvl(c / r), lvl(y)).mean()
    lr = LR1 + 0.5 * (LR0 - LR1) * (1 + math.cos(math.pi * (step - 1) / STEPS))
    for g in opt.param_groups: g["lr"] = lr
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); run.append(float(loss))
    if step % 50 == 0: print(f"step {step}/{STEPS} loss {np.mean(run[-50:]):.4f} lr {lr:.2e} tf_w {float(wts[:, 3].mean()):.4f} {round(time.time() - t0)}s", flush=True)
    if step % EVERY == 0: postfilt.save(model, f"{OUT}/step{step:04d}.pt")
print("DONE", round(time.time() - t0), flush=True)
