"""K=5: a K=4 post-filter checkpoint + one new candidate channel (input columns zero, fusion logit bias TF_BIAS=-6, as I13).
Data: cand4 memmap [n,4,48000] + new5 memmap [n,48000]. Same loss/optimiser/schedule as train_k4x.py.
usage: python train_k5.py <repo> <mix.npy> <cand4.npy> <new5.npy> <init K=4.pt> <out dir> <steps>    env SEED, NUSE, EVERY"""
import math, os, sys, time
import numpy as np, torch
REPO, MIX, C4, N5, INIT, OUT, STEPS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7])
SEED, BATCH, LR0, LR1, EVERY, TF_BIAS = int(os.environ.get("SEED", 2)), 8, 1e-4, 1e-5, int(os.environ.get("EVERY", 250)), -6.0
sys.path.insert(0, REPO)
from torch_pesq import PesqLoss
from src.nrc.models import postfilt
dev = "cuda"; torch.manual_seed(SEED)
old = postfilt.load(INIT); K = old.k
new = postfilt.PostFilter(k=K + 1, ch=old.ch, dils=old.dils)
sd_old, sd = old.state_dict(), new.state_dict()
for k_, v in sd_old.items():
    if k_ not in ("inp.weight", "head.weight", "head.bias"): sd[k_] = v.clone()
w_old, w = sd_old["inp.weight"], torch.zeros_like(sd["inp.weight"])      # F(K+1) | means(K+1) | fpos
w[:, :K + 1], w[:, K + 2:2 * K + 3], w[:, -1] = w_old[:, :K + 1], w_old[:, K + 1:2 * K + 2], w_old[:, -1]
sd["inp.weight"] = w
hw, hb = torch.zeros_like(sd["head.weight"]), torch.zeros_like(sd["head.bias"])
hw[:K + 1], hb[:K + 1] = sd_old["head.weight"], sd_old["head.bias"]; hb[K + 1] = TF_BIAS
sd["head.weight"], sd["head.bias"] = hw, hb
new.load_state_dict(sd)
mix = np.load(MIX, mmap_mode="r"); c4 = np.load(C4, mmap_mode="r"); c5 = np.load(N5, mmap_mode="r")
n = int(os.environ.get("NUSE", len(mix)))
get = lambda ix: torch.from_numpy(np.concatenate([np.asarray(c4[ix]), np.asarray(c5[ix])[:, None]], 1))  # noqa: E731
with torch.no_grad():
    ix = np.arange(0, 64, 8); x = torch.from_numpy(np.asarray(mix[ix, 0], np.float32) / 32768); o = get(ix); r = x.pow(2).mean(-1, keepdim=True).sqrt()
    d = (new.forward_norm(x / r, o / r[:, None])[0] - old.forward_norm(x / r, o[:, :K] / r[:, None])[0]).abs().max() / x.pow(2).mean().sqrt()
    print("start check max|K5-K4| / rms(x) =", float(d), flush=True)
model = new.to(dev).train(); postfilt.save(model, f"{OUT}/step0000.pt")
opt = torch.optim.Adam(model.parameters(), lr=LR0); pesq_loss = PesqLoss(1.0, sample_rate=16000).to(dev)
rng = np.random.default_rng(SEED); perm, pos = rng.permutation(n), 0; t0, run = time.time(), []
lvl = lambda w_, rms=0.1: w_ / (w_.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8) * rms  # noqa: E731
for step in range(1, STEPS + 1):
    if pos + BATCH > n: perm, pos = rng.permutation(n), 0
    ix = np.sort(perm[pos:pos + BATCH]); pos += BATCH
    x = torch.from_numpy(np.asarray(mix[ix, 0], np.float32) / 32768).to(dev); c = torch.from_numpy(np.asarray(mix[ix, 1], np.float32) / 32768).to(dev)
    o = get(ix).to(dev); r = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(postfilt.RMS_EPS)
    y, _, wts, a = model.forward_norm(x / r, o / r[:, None]); y = y / a[:, :1]
    loss = pesq_loss(lvl(c / r), lvl(y)).mean()
    lr = LR1 + 0.5 * (LR0 - LR1) * (1 + math.cos(math.pi * (step - 1) / STEPS))
    for g in opt.param_groups: g["lr"] = lr
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); run.append(float(loss))
    if step % 50 == 0: print(f"step {step}/{STEPS} loss {np.mean(run[-50:]):.4f} lr {lr:.2e} w5 {float(wts[:, K].mean()):.4f} {round(time.time() - t0)}s", flush=True)
    if step % EVERY == 0: postfilt.save(model, f"{OUT}/step{step:04d}.pt")
print("DONE", round(time.time() - t0), flush=True)
