
import sys, time, os, numpy as np, soundfile as sf
sys.path.insert(0, "/content/cvpkg")
from scipy.signal import resample_poly
A = np.load("/content/v5/v5hu_int16.npy", mmap_mode="r")
os.makedirs("/content/ideas/wav_noisy", exist_ok=True)
for i in range(len(A)):
    p = f"/content/ideas/wav_noisy/{i:03d}.wav"
    if not os.path.exists(p): sf.write(p, A[i, 0], 16000, subtype="PCM_16")
from clearvoice import ClearVoice
names = sys.argv[1:]
for name in names:
    cv = ClearVoice(task="speech_enhancement", model_names=[name]); out = np.zeros((400, 48000), np.float32); t0 = time.time()
    for i in range(400):
        y = np.asarray(cv(input_path=f"/content/ideas/wav_noisy/{i:03d}.wav", online_write=False), np.float64).reshape(-1)
        if len(y) == 144000: y = resample_poly(y, 1, 3)
        y = y[:48000] if len(y) >= 48000 else np.pad(y, (0, 48000 - len(y)))
        out[i] = y
        if i % 50 == 0: print(name, i, round(time.time() - t0), flush=True)
    np.save(f"/content/ideas/cand_{name}.npy", out); print(name, "DONE", round(time.time() - t0), flush=True)
