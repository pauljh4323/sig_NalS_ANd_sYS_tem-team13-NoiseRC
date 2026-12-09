#!/bin/bash
# waits for the training pipeline, then scores every checkpoint on v5hu (B noises) and v4 even from CPU candidate caches (CPU only)
FC=/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude
R=$FC/colab/results; D=$R/35_hu_retrain; L=$D/logs; REPO=/content/team_p2
while [ ! -f $L/PIPELINE_DONE ]; do sleep 20; done
python - <<PY
import numpy as np
C=np.zeros((242,3,48000),np.float32)
for s in range(4):
    ix=np.load(f"/content/v4c/cand_idx{s}.npy")
    for k,a in enumerate("zmq"): C[ix,k]=np.load(f"/content/v4c/cand_{a}{s}.npy")
np.save("/content/v4c/v4even_cands.npy",C); print("v4 assembled",C.shape)
PY
cp $R/34_v5_hu/v5hu_cands_cpu.npy /content/v5/
CK="$D/ckpt_ctrl/step0000.pt $D/ckpt_ctrl/step0500.pt $D/ckpt_ctrl/step1000.pt $D/ckpt_ctrl/step1500.pt $D/ckpt_ctrl/step2000.pt $D/ckpt_ctrl/step2500.pt $D/ckpt_ctrl/step3000.pt $D/ckpt_hu/step0500.pt $D/ckpt_hu/step1000.pt $D/ckpt_hu/step1500.pt $D/ckpt_hu/step2000.pt $D/ckpt_hu/step2500.pt $D/ckpt_hu/step3000.pt"
cd $REPO
python $D/eval_ckpts.py $REPO /content/v5/v5hu_int16.npy /content/v5/v5hu_cands_cpu.npy $R/34_v5_hu/v5hu_perclip.csv $D/eval_v5hu.csv 11 $CK > $L/log_eval_v5hu.txt 2>&1
python $D/eval_ckpts.py $REPO $D/v4even_int16.npy /content/v4c/v4even_cands.npy $D/v4even_baseline.csv $D/eval_v4even.csv 11 $CK > $L/log_eval_v4even.txt 2>&1
echo EVAL_DONE > $L/EVAL_DONE
