"""Post-filter fine-tuning for the Hu-A experiment: PostFilter(k=3) initialised from env INIT (3a: ckpt_ctrl/step1000.pt), trained with forward_norm()
and the torch-pesq loss on cached candidates. CTRL and HU runs use the same seed, steps, batch order and schedule; only the data differ.

  loss  : torch_pesq.PesqLoss(1.0, 16000) between clean and y / a0 (z11a level), both rescaled to a fixed rms (level-invariant)
  optim : Adam lr 1e-4 -> 1e-5 cosine over STEPS, batch 8, seed SEED. Checkpoints at step 0 (= post_p2) and every 500 steps.
usage: python train_hu.py <repo> <mix.npy> <cand.npy> <out dir> [steps=3000]"""
import math
import sys
import time

import numpy as np
import torch

REPO, MIX, CAND, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
SEED, BATCH, LR0, LR1, EVERY = 2, 8, 1e-4, 1e-5, 250
sys.path.insert(0, REPO)
from torch_pesq import PesqLoss  # noqa: E402

from src.nrc.models import postfilt  # noqa: E402

dev = "cuda"
torch.manual_seed(SEED)
np.random.seed(SEED)
mix = np.load(MIX, mmap_mode="r")
noisy = torch.from_numpy(np.asarray(mix[:, 0], np.float32) / 32768.0)
clean = torch.from_numpy(np.asarray(mix[:, 1], np.float32) / 32768.0)
cand = torch.from_numpy(np.load(CAND))
n = len(noisy)
import os
model = postfilt.load(os.environ["INIT"], dev)
model.train()
postfilt.save(model, f"{OUT}/step0000.pt")
opt = torch.optim.Adam(model.parameters(), lr=LR0)
pesq_loss = PesqLoss(1.0, sample_rate=16000).to(dev)
gen = torch.Generator().manual_seed(SEED)
perm, pos = torch.randperm(n, generator=gen), 0
t0, run = time.time(), []


def lvl(w, rms=0.1):
    return w / (w.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8) * rms


for step in range(1, STEPS + 1):
    if pos + BATCH > n:
        perm, pos = torch.randperm(n, generator=gen), 0
    ix = perm[pos:pos + BATCH]
    pos += BATCH
    x, c, o = noisy[ix].to(dev), clean[ix].to(dev), cand[ix].to(dev)
    r = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(postfilt.RMS_EPS)
    y, _, _, a = model.forward_norm(x / r, o / r[:, None])
    y = y / a[:, :1]
    loss = pesq_loss(lvl(c / r), lvl(y)).mean()
    lr = LR1 + 0.5 * (LR0 - LR1) * (1 + math.cos(math.pi * (step - 1) / STEPS))
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    run.append(float(loss))
    if step % 50 == 0:
        print(f"step {step}/{STEPS} loss {np.mean(run[-50:]):.4f} lr {lr:.2e} {round(time.time() - t0)}s", flush=True)
    if step % EVERY == 0:
        postfilt.save(model, f"{OUT}/step{step:04d}.pt")
print("DONE", round(time.time() - t0), flush=True)
