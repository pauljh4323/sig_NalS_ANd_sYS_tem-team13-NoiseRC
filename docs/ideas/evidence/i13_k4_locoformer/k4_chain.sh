
set -x
cd /content/ideas
while ! grep -q DONE tf_mix.txt; do sleep 15; done
mkdir -p /content/hu/k4s2 /content/hu/k4s3
SEED=2 python train_k4.py /content/team_p2 /content/hu/mix/mix_ctrl.npy /content/hu/cand/cand_ctrl.npy /content/hu/cand/tf_ctrl.npy /content/hu/k4s2 3000 > k4s2.txt 2>&1 &
SEED=3 python train_k4.py /content/team_p2 /content/hu/mix/mix_ctrl.npy /content/hu/cand/cand_ctrl.npy /content/hu/cand/tf_ctrl.npy /content/hu/k4s3 3000 > k4s3.txt 2>&1 &
wait
touch /content/hu/K4_DONE
