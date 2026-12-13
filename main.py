"""Submission entry point: enhance every .wav under input/ -> output/ (same relative path).

    python main.py [--input input] [--output output] [--config configs/submission.yaml] [--z11a-only] [--timing]

configs/submission.yaml = P2-ens (p2_ens: z11a + MP-SENet DNS + ZipEnhancer -> 5 fusion post-filters, complex-STFT
mean; P2 = the same with one post-filter); --z11a-only runs z11a alone (configs/submission_z11a.yaml, gru_mask). torch runs on the CPU with 4 threads; every model is
loaded once before the first file and the files are processed one at a time.

Any channel count / sample rate is accepted: channels are averaged to mono, non-16 kHz audio is
resampled to 16 kHz for enhancement and back to the original rate. Output keeps the input's
filename, sample rate, length and channel count (the enhanced mono mix is written to every
channel) in the input's sample format (subtype: 16-bit PCM inputs take the original 16-bit path
unchanged; 24/32-bit PCM, 8-bit PCM, float and other subtypes libsndfile can write are kept, anything
else falls back to 16-bit PCM). If a file fails (unreadable, empty, non-finite output), the input is
copied through unchanged and processing continues. CPU-only, offline.
"""
from __future__ import annotations

import argparse
import inspect
import shutil
import sys
import time
from math import gcd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import yaml  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from nrc.io import to_pcm16, write_wav_pcm16  # noqa: E402
from nrc.methods import get_method  # noqa: E402

MODEL_SR = 16000
DEFAULT_CONFIG = REPO_ROOT / "configs" / "submission.yaml"
Z11A_CONFIG = REPO_ROOT / "configs" / "submission_z11a.yaml"
TORCH_THREADS = 4


def load_method(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    params = cfg.get("params") or {}
    method = get_method(cfg["method"], **params)
    if cfg["method"] in ("gru_mask", "p2_fusion", "p2_ens"):  # torch methods: fixed threads, models loaded once, up front
        import torch
        torch.set_num_threads(TORCH_THREADS)
        if cfg["method"] in ("p2_fusion", "p2_ens"):  # p2_ens: exp/r2-p3, post_weights = list (default off)
            from nrc.methods import p2_fusion
            keys = ("weights", "post_weights", "mpsenet_weights", "zip_weights")
            defaults = {k: v.default for k, v in inspect.signature(p2_fusion.enhance).parameters.items()}
            p2_fusion.load_all(*(params.get(k, defaults[k]) for k in keys))
    return method


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    if y.size >= n:
        return y[:n]
    return np.pad(y, (0, n - y.size))


def _write_same_format(dst: Path, y: np.ndarray, sr: int, n_ch: int, info) -> int:
    """Write y (mono float) with the input's channel count, subtype and container; returns clipped count.

    Non-16-bit inputs only: 16-bit PCM stays on the original write path in enhance_file."""
    fmt = info.format if info.format in ("WAV", "WAVEX", "RF64") else "WAV"
    subtype = info.subtype if sf.check_format(fmt, info.subtype) else "PCM_16"
    if subtype == "PCM_16":
        fmt = "WAV"
    n_clipped = int(np.count_nonzero(np.abs(y) > 1.0))
    y = np.clip(y, -1.0, 1.0)
    data = y if n_ch == 1 else np.repeat(y[:, None], n_ch, axis=1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), data, sr, subtype=subtype, format=fmt)
    return n_clipped * n_ch


def enhance_file(method, src: Path, dst: Path) -> int:
    """Enhance one file; returns the number of clipped samples."""
    info = sf.info(str(src))
    x, sr = sf.read(str(src), dtype="float64", always_2d=True)
    n, n_ch = x.shape
    if n == 0:
        raise ValueError("empty file")
    x = x.mean(axis=1)
    if sr != MODEL_SR:
        g = gcd(MODEL_SR, sr)
        x16 = resample_poly(x, MODEL_SR // g, sr // g)
        y16 = np.asarray(method(x16, MODEL_SR), dtype=np.float64)
        y = resample_poly(y16, sr // g, MODEL_SR // g)
    else:
        y = np.asarray(method(x, MODEL_SR), dtype=np.float64)
    y = _fit_length(y, n)
    if not np.isfinite(y).all():
        raise ValueError("non-finite output")
    if info.subtype != "PCM_16":
        return _write_same_format(dst, y, sr, n_ch, info)
    if n_ch == 1:
        return write_wav_pcm16(dst, y, sr)
    # Multi-channel: the enhanced mono mix is written to every channel (input shape preserved).
    pcm, n_clipped = to_pcm16(y)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), np.repeat(pcm[:, None], n_ch, axis=1), sr, subtype="PCM_16")
    return n_clipped * n_ch


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="input")
    parser.add_argument("--output", default="output")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--z11a-only", action="store_true",
                        help="fallback: previous candidate gru_v8p2z11a alone (configs/submission_z11a.yaml)")
    parser.add_argument("--timing", action="store_true", help="print wall seconds per file and per model stage")
    args = parser.parse_args(argv)
    if args.z11a_only:
        args.config = str(Z11A_CONFIG)

    in_dir, out_dir = Path(args.input).resolve(), Path(args.output).resolve()
    if not in_dir.is_dir():
        print(f"error: input directory not found: {in_dir}", file=sys.stderr)
        return 1
    t_load = time.perf_counter()
    method = load_method(args.config)
    t_load = time.perf_counter() - t_load
    files = sorted(p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")

    started = time.perf_counter()
    n_failed = n_clipped = 0
    for src in files:
        rel = src.relative_to(in_dir)
        dst = out_dir / rel
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            n_clipped += enhance_file(method, src, dst)
        except Exception as exc:  # noqa: BLE001  # never abort the batch
            n_failed += 1
            print(f"FAILED {rel}: {type(exc).__name__}: {exc} -> copied input through",
                  file=sys.stderr)
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            except Exception as exc2:  # noqa: BLE001
                print(f"FAILED copy {rel}: {exc2}", file=sys.stderr)
    elapsed = time.perf_counter() - started
    print(f"main.py: processed={len(files)} failed={n_failed} clipped_samples={n_clipped} "
          f"total={elapsed:.1f}s -> {out_dir}")
    if args.timing:
        print(f"timing: model load {t_load:.1f}s; {elapsed / max(len(files), 1):.3f} s/file overall", file=sys.stderr)
        p2 = sys.modules.get("nrc.methods.p2_fusion")
        if p2 is not None and p2.TIMING["files"]:
            tm = p2.TIMING
            n = tm["files"]
            print("timing: s/file " + ", ".join(f"{k} {tm[k] / n:.3f}" for k in ("z11a", "mpsenet", "zip", "post"))
                  + f" (files {tm['files']}, z11a-only fallbacks {tm['fallback']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
