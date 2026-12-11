#!/bin/bash
# Hu-in-training data: 8000 new mixtures where ~30% of noise draws are Hu A + Hu B first 70% + babble halves; candidates only for replaced rows;
# check set v5hu-T (Hu B last 30%) + its candidates.  GPU candidates; training starts separately.
FC=/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude
R=$FC/colab/results; D=$R/38_k4_next; REPO=/content/team_p2; K=/content/k4n; L=$D/logs
mkdir -p $K/mix8k_hu $K/T $D/cache
cd $REPO
MIX_SEED=20271211 python $D/make_mix2.py $FC /content/hu_trainpool $K/mix8k_hu 8000 > $L/log_mix8k_hu.txt 2>&1 || exit 1
python $D/make_checkT.py $FC /content/hu_checkpool $K/T 400 > $L/log_checkT.txt 2>&1 || exit 1
python - <<PY > $L/log_hu_prep.txt 2>&1
import numpy as np, pandas as pd
a=np.load("$K/mix8k_hu/mix_ctrl.npy",mmap_mode="r"); b=np.load("/content/k4n/mix8k/mix_ctrl.npy",mmap_mode="r")
print("ctrl identical to earlier mix8k:", bool((a[:]==b[:]).all()))
m=pd.read_csv("$K/mix8k_hu/mix_meta.csv"); rep=np.where(m.hu_replaced.values)[0]; np.save("$K/rep_idx.npy",rep)
h=np.load("$K/mix8k_hu/mix_hu.npy",mmap_mode="r"); np.save("$K/mix_rep.npy",np.ascontiguousarray(h[rep])); print("replaced",len(rep))
print(m[m.hu_replaced].noise_hu.value_counts().to_string())
PY
python $D/gen_cands4.py $REPO $K/T/v5huT_int16.npy $K/T/cand_T.npy > $L/log_cand_T.txt 2>&1 &
python $D/gen_cands4.py $REPO $K/mix_rep.npy $K/cand_rep.npy > $L/log_cand_rep.txt 2>&1
wait
cp $K/T/v5huT_int16.npy $K/T/cand_T.npy $K/T/v5huT_samples.csv $D/cache/ 2>/dev/null
echo HU_CACHE_DONE > $L/HU_CACHE_DONE
