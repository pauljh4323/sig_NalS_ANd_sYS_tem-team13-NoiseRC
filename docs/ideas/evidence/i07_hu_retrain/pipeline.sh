#!/bin/bash
# Colab pipeline: mixtures (CPU) -> candidates (GPU) -> CTRL and HU training in parallel (GPU). Logs in /content/hu/log_*.txt.
FC=/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude
D=$FC/colab/results/35_hu_retrain
REPO=/content/team_p2
W=/content/hu
L=$D/logs; mkdir -p $L
mkdir -p $W/mix $W/cand $W/ctrl $W/hu
cd $REPO
python -c "import torch_pesq" 2>/dev/null || pip -q install torch-pesq typeguard==2.13.3 torchtyping==0.1.5 > $L/log_pip.txt 2>&1
python -c "import torch_pesq; print('torch_pesq ok')" > $L/log_pesq_check.txt 2>&1
python $D/make_mix.py $FC $D/hu_A $W/mix 4000 > $L/log_mix.txt 2>&1 || exit 1
python $D/gen_cands_gpu.py $REPO $W/mix $W/cand > $L/log_cand.txt 2>&1 || exit 1
python $D/train_hu.py $REPO $W/mix/mix_ctrl.npy $W/cand/cand_ctrl.npy $W/ctrl 3000 > $L/log_train_ctrl.txt 2>&1 &
python $D/train_hu.py $REPO $W/mix/mix_hu.npy $W/cand/cand_hu.npy $W/hu 3000 > $L/log_train_hu.txt 2>&1 &
wait
mkdir -p $D/ckpt_ctrl $D/ckpt_hu
cp $W/ctrl/*.pt $D/ckpt_ctrl/; cp $W/hu/*.pt $D/ckpt_hu/

echo PIPELINE_DONE > $L/PIPELINE_DONE
