#!/bin/bash
# Colab CPU runtime, Drive mounted. Fresh clone of main + fresh virtualenv, so requirements.txt is tested too.
set -e
FC=/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude
K=$FC/colab/results/39_val_k4
OUT=$K/out; mkdir -p $OUT; exec > >(tee $OUT/run.log) 2>&1
cd /content && rm -rf team venv val e2e_in e2e_out
git clone -q https://github.com/pauljh4323/sig_NalS_ANd_sYS_tem-team13-NoiseRC.git team
git -C team checkout -q 22f96db
python $K/apply/apply.py team $FC/colab/results/36_ideas/k4/ckpt_s2/step2500.pt $FC/colab/external/tfloco/tfloco_dns.pth
python --version
pip -q install virtualenv && virtualenv -q venv
venv/bin/pip -q install -r team/requirements.txt
venv/bin/pip -q install pesq==0.0.4
venv/bin/pip freeze > $OUT/pip_freeze.txt
grep -i -E "^(torch|numpy|rotary|einops|packaging|pesq)" $OUT/pip_freeze.txt
cp -r $FC/validation val
venv/bin/python $K/eval_val.py team val $OUT \
  p2=team/weights/post_p2.pt \
  k4=team/weights/post_k4.pt \
  ch96=$FC/colab/results/38_k4_next/ckpt/ck_c96/step6000.pt
# end-to-end check: main.py on the first 5 files must give the same bytes as the evaluation above
mkdir -p e2e_in && cp $(ls val/noisy/*.wav | head -5) e2e_in/
(cd team && ../venv/bin/python main.py --input ../e2e_in --output ../e2e_out --timing)
venv/bin/python - <<'PY'
import numpy as np, soundfile as sf, pathlib
for f in sorted(pathlib.Path("e2e_in").glob("*.wav")):
    ref = pathlib.Path("val_out/k4_peak09") / f.name
    if not ref.is_file():
        print("E2E_NOREF", f.name); continue
    a = sf.read("e2e_out/" + f.name, dtype="int16")[0].astype(int); b = sf.read(ref, dtype="int16")[0].astype(int)
    print("E2E", f.name, "len", len(a), len(b), "max_abs_diff_lsb", int(np.abs(a - b).max()))
PY
echo ALL_DONE
