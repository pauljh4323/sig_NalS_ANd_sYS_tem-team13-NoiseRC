
import sys, numpy as np, torch, onnxruntime as ort
R, OUT, shard, nsh = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(1)
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
sess = ort.InferenceSession(f"{R}/external/zipenhancer/onnx_model.onnx", so, providers=["CPUExecutionProvider"])
arr = np.load(f"{R}/results/12_ood_v4/ood_int16.npy")
win = torch.hann_window(400)
def enh(x):
    wav = torch.from_numpy(x.astype(np.float32) / 32768.0)[None]
    nf = torch.sqrt(wav.shape[1] / (wav.pow(2).sum() + 1e-12))
    sp = torch.stft(wav * nf, 400, 100, 400, win, center=True, return_complex=True)
    mag, pha = (sp.abs() + 1e-9) ** 0.3, torch.angle(sp)
    a, p = sess.run(None, {"noisy_mag": mag.numpy(), "noisy_pha": pha.numpy()})[:2]
    com = torch.polar(torch.from_numpy(a).clamp_min(0) ** (1 / 0.3), torch.from_numpy(p))
    return (torch.istft(com, 400, 100, 400, win, center=True, length=wav.shape[1]) / nf)[0].numpy()
idx = list(range(shard, len(arr), nsh)); out = {}
for n, i in enumerate(idx):
    y = enh(arr[i, 0]); out[i] = np.clip(y * (0.95 / (np.abs(y).max() + 1e-12)) * 32767, -32768, 32767).astype(np.int16)
    if n % 10 == 0: print(shard, n, len(idx), flush=True)
np.save(f"{OUT}/zip_shard{shard}.npy", np.stack([np.array([i for i in idx]), ] ) if False else np.array([[i] for i in idx]))
np.save(f"{OUT}/zip_out{shard}.npy", np.stack([out[i] for i in idx]))
print("DONE", shard, flush=True)
