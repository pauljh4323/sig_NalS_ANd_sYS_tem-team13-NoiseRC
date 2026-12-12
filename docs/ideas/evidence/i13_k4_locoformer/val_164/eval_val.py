"""CPU evaluation on the 164 validation files: P2 (as submitted), K=4 step 2500, K=4 ch96. Candidates are computed once.
usage: python eval_val.py <patched repo> <validation dir> <out dir (Drive)> <name=post.pt> ...
Each output is written as main.py writes it (to_pcm16 -> wav), then scored: PESQ-WB and SNR against clean."""
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO, VAL, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
POSTS = {n: str(Path(p).resolve()) for n, p in (a.split("=", 1) for a in sys.argv[4:])}
sys.path.insert(0, str(REPO / "src"))
from pesq import pesq  # noqa: E402

from nrc.ext import mpsenet, tflocoformer, zipenhancer  # noqa: E402
from nrc.io import write_wav_pcm16  # noqa: E402
from nrc.methods import gru_mask  # noqa: E402
from nrc.models import postfilt  # noqa: E402

torch.set_num_threads(min(4, os.cpu_count() or 1))  # 4 threads on 2 cores is much slower
W = REPO / "weights"
models = {n: postfilt.load(p) for n, p in POSTS.items()}
OUT.mkdir(parents=True, exist_ok=True)
names = sorted(p.name for p in (VAL / "noisy").glob("*.wav"))
clean_of = lambda n: VAL / "clean" / n.replace("_noisy.wav", ".wav")
assert names and all(clean_of(n).is_file() for n in names), "noisy/clean file names differ"
keys = [f"{n}{s}" for n in models for s in ("", "_peak09")]
prev = OUT / "val_perclip.csv"
rows = list(csv.DictReader(open(prev, newline=""))) if prev.is_file() else []  # resume
n_old, t_start = len(rows), time.time()
for i, name in enumerate(names[n_old:], start=n_old):
    x = sf.read(VAL / "noisy" / name, dtype="float64")[0]
    c = sf.read(clean_of(name), dtype="float64")[0]
    t = [time.perf_counter()]
    z = gru_mask.enhance(x, 16000, weights=str(W / "gru_v8p2z11a.pt"), device="cpu", level_norm=True,
                         level_mode="rms_norm", target_rms=0.079130)
    t.append(time.perf_counter())
    m = mpsenet.enhance(x, W / "mpsenet_dns.pt", quantize=True)
    t.append(time.perf_counter())
    q = zipenhancer.enhance(x, W / "zipenhancer.pt", quantize=True)
    t.append(time.perf_counter())
    tf = tflocoformer.enhance(x, W / "tfloco_dns.pth")
    t.append(time.perf_counter())
    row = {"file": name, **{k: f"{v:.3f}" for k, v in zip(("t_z11a", "t_mpsenet", "t_zip", "t_tfloco"), np.diff(t))}}
    for key in keys:
        base = key.removesuffix("_peak09")
        model = models[base]
        t0 = time.perf_counter()
        y = postfilt.enhance(model, x, [z, m, q, tf][:model.k])
        if key == base:
            row[f"t_post_{base}"] = f"{time.perf_counter() - t0:.3f}"
        else:
            y = y * (0.9 / float(np.max(np.abs(y))))
        dst = Path("/content/val_out") / key / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_wav_pcm16(dst, y, 16000)
        e = sf.read(dst, dtype="float64")[0]
        row[f"pesq_{key}"] = f"{pesq(16000, c, e, 'wb'):.4f}"
        row[f"snr_{key}"] = f"{10 * np.log10(np.sum(c ** 2) / (np.sum((c - e) ** 2) + 1e-20)):.4f}"
    rows.append(row)
    if i < 3 or i % 5 == 4 or i == len(names) - 1:
        with open(OUT / "val_perclip.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        done = time.time() - t_start
        line = f"{i + 1}/{len(names)} {done:.0f}s eta {done / (i + 1 - n_old) * (len(names) - i - 1) / 60:.0f}min threads {torch.get_num_threads()} " + " ".join(
            f"{k}={np.mean([float(r['pesq_' + k]) for r in rows]):.4f}/{np.mean([float(r['snr_' + k]) for r in rows]):.2f}dB"
            for k in keys)
        print(line, flush=True)
        (OUT / "progress.txt").write_text(line + "\n")
(OUT / "DONE").write_text("done\n")
