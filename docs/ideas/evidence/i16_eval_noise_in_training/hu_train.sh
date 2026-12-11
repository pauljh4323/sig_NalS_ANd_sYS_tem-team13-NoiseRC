#!/bin/bash
# After HU_CACHE_DONE: build 12k Hu-in-training set (old 4000 ctrl + 8000 with ~30% Hu draws), train K=4 ch64 6000 steps seed 3 from K=4 s2 step2500
# (same recipe as run b2 = the control), baselines on the time-split check set T, then eval steps 4000/5000/6000 on T, v5hu, v4even.
FC=/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude
R=$FC/colab/results; D=$R/38_k4_next; REPO=/content/team_p2; K=/content/k4n; L=$D/logs
INIT=$R/36_ideas/k4/ckpt_s2/step2500.pt
while [ ! -f $L/HU_CACHE_DONE ]; do sleep 20; done
python - <<PY > $L/log_hu_assemble.txt 2>&1
import numpy as np, shutil
rep=np.load("$K/rep_idx.npy"); cr=np.load("$K/cand_rep.npy",mmap_mode="r"); mr=np.load("$K/mix_rep.npy",mmap_mode="r")
assert len(rep)==len(cr)==len(mr)
shutil.copyfile("$K/cand12k.npy","$K/cand12k_hu.npy"); shutil.copyfile("$K/mix12k.npy","$K/mix12k_hu.npy")
c=np.load("$K/cand12k_hu.npy",mmap_mode="r+"); m=np.load("$K/mix12k_hu.npy",mmap_mode="r+")
c[4000+rep]=cr; m[4000+rep]=mr; c.flush(); m.flush()
print("assembled; replaced rows", len(rep), "changed rows differ from ctrl:", bool((np.asarray(m[4000+rep[:20]])!=np.load("$K/mix12k.npy",mmap_mode="r")[4000+rep[:20]]).any()))
PY
mkdir -p $K/ck_hu
cd $REPO
SEED=3 EVERY=500 CH=64 python $D/train_k4x.py $REPO $K/mix12k_hu.npy $K/cand12k_hu.npy $INIT $K/ck_hu 6000 > $L/train_hu.txt 2>&1 &
export ARR=$K/T/v5huT_int16.npy CAND=$K/T/cand_T.npy SET=T WORKERS=4
python $D/eval_k4x.py k4s2 $INIT > $L/eval_T_base.txt 2>&1
python $D/eval_k4x.py b2 $K/ck_b2/step6000.pt >> $L/eval_T_base.txt 2>&1
python $D/eval_k4x.py b $K/ck_b/step5000.pt >> $L/eval_T_base.txt 2>&1
for s in 4000 5000 6000; do
  p=$K/ck_hu/step$s.pt
  while [ ! -f $p ]; do sleep 30; done; sleep 20
  ARR=$K/T/v5huT_int16.npy CAND=$K/T/cand_T.npy SET=T WORKERS=6 python $D/eval_k4x.py hu $p >> $L/eval_hu.txt 2>&1
  ARR=/content/v5/v5hu_int16.npy CAND=/content/v5/v5hu_cands4.npy SET=v5hu WORKERS=6 python $D/eval_k4x.py hu $p >> $L/eval_hu.txt 2>&1
  ARR=/content/v5/v4even_int16.npy CAND=/content/v5/v4even_cands4.npy SET=v4even WORKERS=6 python $D/eval_k4x.py hu $p >> $L/eval_hu.txt 2>&1
done
echo HU_ALL_DONE > $L/HU_ALL_DONE
