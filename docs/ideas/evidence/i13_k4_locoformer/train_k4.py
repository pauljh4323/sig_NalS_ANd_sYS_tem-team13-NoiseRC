
"""K=4 PostFilter (z11a, MP-SENet DNS, ZipEnhancer, TF-Locoformer) initialised from post_p2 (k=3): old channels are copied, every input
channel of the new candidate is zero, its fusion logit starts at TF_BIAS (a softmax weight of exactly 0 would get no gradient).
usage: python train_k4.py <repo> <mix.npy> <cand3.npy> <tf.npy> <out dir> [steps]   env SEED"""
import math, os, sys, time
import numpy as np, torch
REPO, MIX, C3, TF, OUT = sys.argv[1:6]
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 3000
SEED, BATCH, LR0, LR1, EVERY, TF_BIAS = int(os.environ.get("SEED", 2)), 8, 1e-4, 1e-5, 500, float(os.environ.get("TF_BIAS", -6.0))
sys.path.insert(0, REPO)
from torch_pesq import PesqLoss
from src.nrc.models import postfilt
dev = "cuda"; torch.manual_seed(SEED); np.random.seed(SEED)
old = postfilt.load(f"{REPO}/weights/post_p2.pt")
new = postfilt.PostFilter(k=4, ch=old.ch, dils=old.dils)
sd_old, sd = old.state_dict(), new.state_dict()
for k_, v in sd_old.items():
    if k_ not in ("inp.weight", "head.weight", "head.bias"): sd[k_] = v.clone()
w_old = sd_old["inp.weight"]                                   # [ch, 9, 3, 3]: F(4) | means(4) | fpos
w = torch.zeros_like(sd["inp.weight"])                         # [ch, 11, 3, 3]: F(5) | means(5) | fpos
w[:, 0:4], w[:, 5:9], w[:, 10] = w_old[:, 0:4], w_old[:, 4:8], w_old[:, 8]
sd["inp.weight"] = w
hw, hb = torch.zeros_like(sd["head.weight"]), torch.zeros_like(sd["head.bias"])
hw[:4], hb[:4] = sd_old["head.weight"], sd_old["head.bias"]; hb[4] = TF_BIAS
sd["head.weight"], sd["head.bias"] = hw, hb
new.load_state_dict(sd)
mix = np.load(MIX, mmap_mode="r")
noisy = torch.from_numpy(np.asarray(mix[:, 0], np.float32) / 32768.0); clean = torch.from_numpy(np.asarray(mix[:, 1], np.float32) / 32768.0)
cand = torch.from_numpy(np.concatenate([np.load(C3), np.load(TF)[:, None]], 1))
n = len(noisy)
with torch.no_grad():   # start-point check against K=3
    ix = torch.arange(0, 64, 8); x = noisy[ix]; r = x.pow(2).mean(-1, keepdim=True).sqrt()
    y3 = old.forward_norm(x / r, cand[ix, :3] / r[:, None])[0]; y4 = new.forward_norm(x / r, cand[ix] / r[:, None])[0]
    print("start check: max|y4-y3| / rms(y3) =", float((y4 - y3).abs().max() / y3.pow(2).mean().sqrt()), flush=True)
model = new.to(dev).train(); postfilt.save(model, f"{OUT}/step0000.pt")
opt = torch.optim.Adam(model.parameters(), lr=LR0); pesq_loss = PesqLoss(1.0, sample_rate=16000).to(dev)
gen = torch.Generator().manual_seed(SEED); perm, pos = torch.randperm(n, generator=gen), 0; t0, run = time.time(), []
lvl = lambda w_, rms=0.1: w_ / (w_.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8) * rms
for step in range(1, STEPS + 1):
    if pos + BATCH > n: perm, pos = torch.randperm(n, generator=gen), 0
    ix = perm[pos:pos + BATCH]; pos += BATCH
    x, c, o = noisy[ix].to(dev), clean[ix].to(dev), cand[ix].to(dev)
    r = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(postfilt.RMS_EPS)
    y, _, wts, a = model.forward_norm(x / r, o / r[:, None]); y = y / a[:, :1]
    loss = pesq_loss(lvl(c / r), lvl(y)).mean()
    lr = LR1 + 0.5 * (LR0 - LR1) * (1 + math.cos(math.pi * (step - 1) / STEPS))
    for g in opt.param_groups: g["lr"] = lr
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); run.append(float(loss))
    if step % 50 == 0: print(f"step {step}/{STEPS} loss {np.mean(run[-50:]):.4f} lr {lr:.2e} tf_w {float(wts[:, 3].mean()):.4f} {round(time.time() - t0)}s", flush=True)
    if step % EVERY == 0: postfilt.save(model, f"{OUT}/step{step:04d}.pt")
print("DONE", round(time.time() - t0), flush=True)
