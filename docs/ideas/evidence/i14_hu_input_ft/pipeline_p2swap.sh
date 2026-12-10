#!/bin/bash
# 3a P2-level comparison: swapped MP-SENet (ctrl-ft / hu-ft) -> candidates (GPU) -> continue post-filter 1000 steps from ckpt_ctrl/step1000 (both arms) -> v5hu scores (CPU)
FC=/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude
R=$FC/colab/results; D=$R/37_hu_input_ft; H=$R/35_hu_retrain; REPO=/content/team_p2
W=/content/p2swap; L=$D/logs; mkdir -p $L $W/cand $W/ctrl $W/hu $D/cache $D/ckpt_ctrl $D/ckpt_hu
cd $REPO
python -c "import torch_pesq" 2>/dev/null || pip -q install torch-pesq typeguard==2.13.3 torchtyping==0.1.5 > $L/log_pip.txt 2>&1
python $D/gen_cands_swap.py $REPO /content/hu/mix $W/cand /content/mpw/ctrl.pt /content/mpw/hu.pt > $L/log_cand.txt 2>&1 || exit 1
cp $W/cand/*.npy $D/cache/   # backup
INIT=$H/ckpt_ctrl/step1000.pt python $D/train_cont.py $REPO /content/hu/mix/mix_ctrl.npy $W/cand/cand_ctrl.npy $W/ctrl 1000 > $L/log_train_ctrl.txt 2>&1 &
INIT=$H/ckpt_ctrl/step1000.pt python $D/train_cont.py $REPO /content/hu/mix/mix_hu.npy $W/cand/cand_hu.npy $W/hu 1000 > $L/log_train_hu.txt 2>&1 &
wait
cp $W/ctrl/*.pt $D/ckpt_ctrl/; cp $W/hu/*.pt $D/ckpt_hu/
python - <<PY
import numpy as np, sys
sys.path.insert(0,"$REPO")
from src.nrc.ext import mpsenet
b=np.load("$R/34_v5_hu/v5hu_cands_cpu.npy")
for a in ("ctrl","hu"):
    m=np.load("$D/eval/mp_%s_v5hu_f32.npy"%a)
    c=b.copy()
    for i in range(len(c)): c[i,1]=mpsenet.quantize_like_ext_infer(m[i].astype(np.float64))
    np.save("$W/v5hu_cands_%s.npy"%a,c); print(a,c.shape,flush=True)
PY
mkdir -p /content/v5; cp $R/34_v5_hu/v5hu_int16.npy /content/v5/
for a in ctrl hu; do
  python $H/eval_ckpts.py $REPO /content/v5/v5hu_int16.npy $W/v5hu_cands_$a.npy $R/34_v5_hu/v5hu_perclip.csv $D/eval/p2swap_$a.csv 11 $D/ckpt_$a/step0500.pt $D/ckpt_$a/step1000.pt > $L/log_eval_$a.txt 2>&1
done
echo EVAL_DONE > $L/EVAL_DONE
