# TF-Locoformer DNS 가중치

- 출처: https://github.com/merlresearch/tf-locoformer (Mitsubishi Electric Research Laboratories), commit 7a615460d347ff7334a13dbb831d16280da72cdc
- 원본 경로: `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth`
- 여기 파일: `tfloco_dns.pth` (이름만 바꿨고 내용은 그대로)
- 크기 59,972,116 B, sha256 `6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666` (원본 LFS 기록과 일치)
- 라이선스: Apache-2.0 (`LICENSE.md`, 원본 저장소의 사본)
- 인용: K. Saijo, G. Wichern, F. G. Germain, Z. Pan, J. Le Roux, "TF-Locoformer: Transformer with Local Modeling by Convolution for Speech Separation and Enhancement," IWAENC 2024.

## 받는 방법

Git LFS 파일이다. `git lfs install` 후 `git lfs pull --include="docs/ideas/evidence/i13_k4_locoformer/weights/tfloco/*"`.
받은 파일 크기가 약 60 MB인지 확인한다(133 B 안팎이면 포인터만 받은 것).

모델 설정과 입력 처리는 `../../../../I13_k4_locoformer.md`를 따른다.
