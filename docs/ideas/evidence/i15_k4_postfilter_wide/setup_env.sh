#!/bin/bash
# restores the Colab working set after a runtime reset (team code, TF-Locoformer, eval sets, mixtures). Log: /content/setup.log
FC=/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude
R=$FC/colab/results
cd /content
if [ ! -d team_p2 ]; then git clone -q https://github.com/pauljh4323/sig_NalS_ANd_sYS_tem-team13-NoiseRC.git team_p2 && (cd team_p2 && git checkout -q 22f96db); fi
[ -d tf-locoformer ] || git clone -q --depth 1 https://github.com/merlresearch/tf-locoformer.git
TFD=$FC/colab/external/tfloco; mkdir -p $TFD
if [ ! -s $TFD/tfloco_dns.pth ]; then
  curl -sL "https://media.githubusercontent.com/media/merlresearch/tf-locoformer/main/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth" -o $TFD/tfloco_dns.pth
fi
cp $TFD/tfloco_dns.pth /content/tfloco_dns.pth
python -c "import pesq, torch_pesq" 2>/dev/null || pip -q install rotary-embedding-torch einops pesq torch-pesq typeguard==2.13.3 torchtyping==0.1.5
mkdir -p /content/ideas /content/v5 /content/hu/mix /content/k4n
cp $R/36_ideas/ideas_lib.py $R/36_ideas/tf_run.py $R/36_ideas/k4/ideas_lib4.py /content/ideas/
cp $R/34_v5_hu/v5hu_int16.npy $R/34_v5_hu/v5hu_cands_cpu.npy $R/35_hu_retrain/v4even_int16.npy /content/v5/
cp $R/36_ideas/res/cand_TF_Locoformer_DNS.npy $R/36_ideas/res/pesq_c2500.npy /content/ideas/
cp $R/36_ideas/k4/res/k4_v5hu_scores.pkl /content/k4n/base_k4_v5hu.pkl
cp $R/37_hu_input_ft/mix/mix_ctrl.npy $R/37_hu_input_ft/mix/mix_meta.csv /content/hu/mix/
ls -la /content/tfloco_dns.pth /content/team_p2/weights | head -20
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
