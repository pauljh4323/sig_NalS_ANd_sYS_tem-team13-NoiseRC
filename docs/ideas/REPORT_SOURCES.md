# 최종 보고서·README용 출처 정리 (2026-12-12 작성, 12-13 검증 점수 추가)

보고서 본문이 아니라 **출처와 사실 확인용 자료**다. 대상 구성은 K=4(z11a, MP-SENet DNS, ZipEnhancer, TF-Locoformer DNS → 후처리 필터)다. 팀원이 실제로 학습·제출하는 내용이 다르면 그에 맞게 고친다.

표시: **[확인]** 이번에 파일·원문·Crossref로 대조함 / **[README]** 팀원 `main`의 README 기록을 옮김(다시 검증하지 않음) / **[확인 필요]** 아직 확인하지 못함.

## 0. 제출 전에 먼저 볼 것

1. **제출 횟수**: 공지 원문의 "팀당 주 1회"는 막바지에 **하루 1회로 풀렸다**(2026-12-13 사용자 확인). 12-13에도 1회 제출할 수 있다.
2. **TF-Locoformer 가중치는 저장소에 넣어야 한다.** 사본: CJY-ideas `docs/ideas/evidence/i13_k4_locoformer/weights/tfloco/tfloco_dns.pth`(Git LFS). 공지: "추론에 필요한 가중치와 설정을 제출본에 포함해, 실행 중 추가 다운로드가 필요하지 않도록". 파일 59,972,116 B(약 60 MB)라 Git LFS 권장(GitHub는 50 MB 초과 시 경고, 100 MB 초과 거부).
3. **`requirements.txt`**: TF-Locoformer 코드(`standalone/tflocoformer_separator.py`)는 `rotary-embedding-torch`와 `packaging`을 import한다 [확인]. 추가하고 버전을 고정한다. 코드도 `src/nrc/ext/`에 넣고 LICENSE와 SOURCE.md를 함께 둔다.
4. **Validation PESQ-WB와 SNR (164개)**: 12-13에 측정했다(아래 표, Colab CPU, `pesq==0.0.4`). README와 보고서에는 **제출하는 구성의 값**을 적는다.

| 구성 | 피크 0.9 적용 (PESQ / SNR) | 적용 안 함 (PESQ / SNR) |
|---|---|---|
| P2 (현재 제출) | 3.8823 / −3.51 dB | 3.8431 / −0.02 dB (README의 3.8430 / −0.02 재현) |
| K=4, ch 48, step 2500 | 3.9570 / −3.58 dB | 3.8541 / 0.03 dB |
| K=4, ch 96, step 6000 | **3.9859** / −3.56 dB | 3.7833 / 0.04 dB |

   ch 96은 피크 0.9 없이 쓰면 P2보다 낮다. **반드시 같이 적용한다.** SNR이 −3.5 dB로 내려가는 것은 출력 음량을 키워 저장하기 때문이다. 적용 코드는 `evidence/i13_k4_locoformer/apply/`(`python apply.py <팀 저장소 복사본> <후처리 .pt> <tfloco_dns.pth>`), ch 96 가중치는 `evidence/i15_k4_postfilter_wide/weights/`, 파일별 점수는 `evidence/i13_k4_locoformer/val_164/`. K=4(ch 48) 적용본의 `main.py` 출력 5개는 점수 측정 출력과 0 LSB 차이였다. Colab 2코어에서 K=4는 파일당 약 88초(TF 54초, ZipEnhancer 18초, MP-SENet 14초)였고, 팀원 노트북 시간은 재지 않았다.
5. 새로 내려받아 README 명령으로 실행되는지(LFS 파일 포함) 확인한다.
6. 일정: 챌린지 12-13까지, 최종 보고서 12-14까지(A4 10쪽 내외, 11 pt).

## 1. 제출 이력

| 태그 | 날짜(커밋) | 모델 | Validation PESQ / SNR [README] | 숨김 셋(리더보드) |
|---|---|---|---|---|
| `sub-20261129` | 11-29 | `gru_v8p2zw80` (BiGRU 마스크) | 3.6393 / 1.06 dB | 3.0931 |
| `sub-20261203` | 12-03 | `gru_v8p2z11a` (극좌표 복소 마스크) | 3.6893 / −0.15 dB | 3.291 |
| `sub-20261209` | 12-09 | P2 (z11a + MP-SENet + ZipEnhancer → 후처리) | 3.8430 / −0.02 dB | 3.6179 |

숨김 셋 값은 12-11에 확인한 리더보드 기록이다. 보고서를 낼 때 시트에서 다시 확인한다.

## 2. 사전학습 모델

| 모델 | 코드·버전 | 가중치 | 라이선스 | 사용 방식 |
|---|---|---|---|---|
| MP-SENet | github.com/yxlu-0102/MP-SENet, commit 89932cf [README] | `g_best_dns` (DNS Challenge 학습) | MIT [README] | 고정, 후보 |
| ZipEnhancer | ModelScope `iic/speech_zipenhancer_ans_multiloss_16k_base`, modelscope 1.20.1 [README] | 같은 저장소 | Apache-2.0 [README] | 고정, 후보 |
| TF-Locoformer | github.com/merlresearch/tf-locoformer, commit 7a615460 (2025-08-08) [확인] | `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth`, LFS sha256 `6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666` [확인] | Apache-2.0 (저장소 README "Released under Apache-2.0") [확인] | 고정, 후보 |

TF-Locoformer 적용: `TFLocoformerSeparator(num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft", n_heads=4, flash_attention=False, ffn_type=["swiglu_conv1d","swiglu_conv1d"], ffn_hidden_dim=[384,384], conv1d_kernel=4, conv1d_shift=1, dropout=0.0, eps=1e-5)`, STFT 256/128 Hann, 출력 복소 스펙트럼을 그대로 iSTFT.

## 3. 학습 계보와 데이터

| 단계 | 누가 | 시작점 | 데이터 | 설정 |
|---|---|---|---|---|
| z11a | 팀원 | README의 `gru_v8p2z*` 계열 | 챌린지 train + LibriSpeech + 외부 잡음 6종 + 합성 잡음 [README] | cmag + torch-pesq [README] |
| P2 후처리 `post_p2` | 팀원 | 처음부터 | 혼합 8,000개, 외부 잡음 6종 train_pool [README] | −PESQ, 16,000 step, step 1000 선택 [README] |
| **K=4 후처리** (I13) | CJY | **팀원 `post_p2.pt`** (새 입력은 0, 융합 로짓 −6) [확인] | 혼합 4,000개(아래 A) | PESQ 손실, Adam 1e-4→1e-5 cosine, batch 8, 3,000 step, step 2500 |
| 폭 확장 (I15) | CJY | K=4 step 2500 | 혼합 12,000개(A와 같은 규칙) | 6,000 step, ch 64/96/128 |
| 평가 잡음 포함 (I16) | CJY | K=4 step 2500 | 12,000개 중 2,353개의 잡음을 Hu + babble로 교체 | ch 64, 6,000 step |

**정정**: 이전 문서(I13, `k4_locoformer_handoff.md`)에는 K=4가 "CTRL 이어 학습 가중치에서 시작"이라고 적혀 있었다. 틀렸다. K=4 step 0의 점수(v5hu 3.6296)와 저장된 텐서가 팀원의 원래 `post_p2.pt`와 일치한다. CTRL은 **혼합 데이터만** K=4 학습에 쓰였고 가중치는 계보에 없다.

**데이터 A(K=4 혼합)**: clean은 챌린지 train 80% + LibriSpeech train-clean-100 20%. 잡음은 챌린지 train 50% + 외부 풀 50%(FSD50K train 부분, ESC-50, MUSAN, NOISEX-92 14종(babble 제외), DEMAND train 9곳). SNR은 {0,5,10,15} dB를 9.0/23.0/33.2/34.8%로 뽑아 ±2.5 dB, 20%는 U(−5,20). 시드 20261210(추가 8,000개는 20271211). Validation은 학습에 쓰지 않았다.

**I16 가중치를 쓰는 경우에만 추가**: Hu 100 비음성(HF `s3prl/Nonspeech`)의 평가용 파일 앞 70%와 NOISEX-92 babble(SPIB `babble.mat`)을 학습에 넣었다고 적는다.

## 4. 외부 데이터 라이선스

| 데이터 | 라이선스 | 사용 단계 |
|---|---|---|
| LibriSpeech train-clean-100 | CC BY 4.0 [README] | z11a, K=4 이후 |
| DEMAND | CC BY-SA 3.0 [README] | z11a, post_p2, K=4 이후 |
| ESC-50 | CC BY-NC 3.0 [README] | 〃 |
| MUSAN | CC BY 4.0 [README] | 〃 |
| FSD50K | CC BY 4.0, 클립별 CC0/BY/BY-NC/Sampling+ [README] | 〃 (z11a·post_p2는 eval 분할 [README], K=4는 train 부분) |
| WHAM! | CC BY-NC 4.0 [README] | z11a, post_p2 |
| UrbanSound8K | CC BY-NC 4.0 [README] | z11a, post_p2 |
| NOISEX-92 | 오픈 라이선스 없음. © TNO (1990), NOISE-ROM-0, 이용 조건 문구 없음 [확인: SPIB 페이지] | K=4 이후 (14종), I16은 babble |
| Hu 100 Nonspeech | 라이선스 문구 없음. 사용 시 Hu & Wang (2010) 인용 요청 [확인: 원 페이지의 2020년 보관본] | I16만 |

FSD50K 분할이 단계마다 다르게 적혀 있다. 보고서에 쓰기 전에 실제 학습 저장소의 `docs/external_data.md`와 대조한다. DEMAND는 Zenodo(1227121)의 라이선스 칸은 CC BY 4.0, 설명 본문은 CC BY-SA 3.0이다 [확인]. 보고서에는 본문 값(BY-SA 3.0)을 적는다.

### NOISEX-92와 Hu를 어떻게 다룰지

- 챌린지 배포 데이터의 잡음 자체가 Hu(비음성)와 NOISEX-92로 확인됐다(I06, I07: train에 Hu 74종 + NOISEX 14종). 공지는 외부 데이터에 출처·범위·활용 기록을 요구하며 라이선스 조건은 적혀 있지 않다.
- 우리는 원본 음성을 저장소에 올리지 않는다. 올라가는 것은 학습된 작은 가중치다.
- Hu는 원 페이지가 밝힌 사용 방법(Hu & Wang 2010 인용)을 따르면 된다. NOISEX-92는 배포 페이지에 저작권자(TNO)만 있고 사용 방법은 적혀 있지 않으므로 출처와 저작권을 표기한다.
- 둘 다 "오픈 라이선스"는 아니다. 법률 판단은 하지 않았다.
- **걱정되면**: 팀원이 학습할 때 외부 풀에서 NOISEX를 빼고, I16(Hu 원본 학습)은 쓰지 않는다. 같은 14종은 챌린지 train 잡음에 이미 있어 영향이 작을 것으로 본다 [추정, 측정하지 않음]. 확실히 하려면 조교에게 묻는다.
- 보고서 문구 예: "NOISEX-92(© TNO, SPIB 배포)와 Hu 100 Nonspeech(Hu & Wang 2010 인용)는 명시된 오픈 라이선스가 없어 수업 과제 목적의 학습에만 사용했고 원본은 재배포하지 않았다."

## 5. 참고 문헌

**모델** [확인: Crossref]
- Y.-X. Lu, Y. Ai, Z.-H. Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra," Interspeech 2023. doi:10.21437/interspeech.2023-1441
- H. Wang, B. Tian, "ZipEnhancer: Dual-Path Down-Up Sampling-based Zipformer for Monaural Speech Enhancement," ICASSP 2025. doi:10.1109/icassp49660.2025.10888703
- K. Saijo, G. Wichern, F. G. Germain, Z. Pan, J. Le Roux, "TF-Locoformer: Transformer with Local Modeling by Convolution for Speech Separation and Enhancement," IWAENC 2024. doi:10.1109/iwaenc61483.2024.10694313

**평가 지표·손실**
- A. W. Rix, J. G. Beerends, M. P. Hollier, A. P. Hekstra, "Perceptual evaluation of speech quality (PESQ)," ICASSP 2001. doi:10.1109/icassp.2001.941023 [확인]
- ITU-T Recommendation P.862.2 (광대역 PESQ) [확인 필요: 판 번호]
- J. M. Martín-Doñas, A. M. Gomez, J. A. Gonzalez, A. M. Peinado, "A Deep Learning Loss Function Based on the Perceptual Evaluation of the Speech Quality," IEEE SPL 2018. doi:10.1109/lsp.2018.2871419 [확인] (PESQ 손실의 배경 문헌)
- 구현: Python `pesq` 0.0.4(채점), `torch-pesq`(학습 손실). `torch-pesq`가 위 논문의 어느 부분을 따르는지는 저장소에서 확인한다 [확인 필요].

**데이터**
- V. Panayotov 외, "Librispeech: An ASR corpus based on public domain audio books," ICASSP 2015. doi:10.1109/icassp.2015.7178964 [확인]
- J. Thiemann, N. Ito, E. Vincent, "The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)," POMA 2013. doi:10.1121/1.4799597 [확인]
- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," ACM MM 2015. doi:10.1145/2733373.2806390 [확인]
- D. Snyder, G. Chen, D. Povey, "MUSAN: A Music, Speech, and Noise Corpus," arXiv:1510.08484, 2015 [확인 필요]
- E. Fonseca 외, "FSD50K: An Open Dataset of Human-Labeled Sound Events," IEEE/ACM TASLP 2022. doi:10.1109/taslp.2021.3133208 [확인]
- G. Wichern 외, "WHAM!: Extending Speech Separation to Noisy Environments," Interspeech 2019. doi:10.21437/interspeech.2019-2821 [확인]
- J. Salamon, C. Jacoby, J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research," ACM MM 2014. doi:10.1145/2647868.2655045 [확인]
- A. Varga, H. J. M. Steeneken, "Assessment for automatic speech recognition: II. NOISEX-92," Speech Communication 1993. doi:10.1016/0167-6393(93)90095-3 [확인]
- G. Hu, D. L. Wang, "A Tandem Algorithm for Pitch Estimation and Voiced Speech Segregation," IEEE TASLP 2010. doi:10.1109/tasl.2010.2041110 [확인] (Hu 100 비음성 원 페이지가 인용을 요청한 논문, vol. 18, pp. 2067-2079)
- C. K. A. Reddy 외, "The INTERSPEECH 2020 Deep Noise Suppression Challenge," Interspeech 2020. doi:10.21437/interspeech.2020-3038 [확인] (MP-SENet·TF-Locoformer DNS 가중치의 학습 데이터 배경)

## 6. 보고서에 쓸 수 있는 실험 근거

모든 값은 CPU 출력 → 피크 0.9 → int16 → `pesq` 0.0.4 WB. v5hu는 학습에 넣지 않은 Hu 파일과 babble 후반부로 만든 우리 대리 평가셋 400개다(I16 모델에는 해당하지 않음).

| 실험 | 결과 | 문서 |
|---|---|---|
| 저장 시 피크 0.9 정규화 | v4 clean 482에서 +0.036 | I01 |
| 후처리 이어 학습(CTRL) | v5hu +0.031, 시드 3개 재현 | I07, I09 |
| Hu A를 학습에 추가 | 대조 대비 +0.007, 기준 +0.02 미달 | I07 |
| 후처리 출력 평균, 부호 반전 TTA, 시간 이동 TTA | 이득 없음 또는 하락 | I09, I10, I04 |
| 새 후보 6종 | TF-Locoformer만 유망 | I11 |
| **K=4 + TF-Locoformer** | v5hu 3.6625 → 3.777 (+0.114 [+0.096, +0.132]), 시드 2개 동일 | I13 |
| 입력 모델(MP-SENet) Hu 미세조정 | +0.009, 효과 작음 | I14 |
| 폭·데이터·스텝 확장 | ch 96 3.8129 (+0.036, 시드 1개) | I15 |
| 5번째 후보 3종 | +0.001 이하, 기각 | I15 |
| 평가 잡음 학습 | 점검 세트 +0.016, 효과 작음 | I16 |

한계로 적을 수 있는 것: 대리 평가셋과 숨김 셋의 비교점이 3개뿐이다. v5hu에서 체크포인트를 골랐다. PESQ는 어려운 파일에서 GPU/CPU 출력 차이에 민감했다(I07). K=4는 CPU 시간이 파일당 약 11.5초 더 든다. 가장 낮은 SNR(−10/−5 dB) 구간이 약하다(I03, P2 기준).

**쓰지 않은 것**: 잡음 원본을 찾아 빼는 방법(I12)은 규정 확인이 필요해 어떤 모델에도 쓰지 않았다.

## 7. AI 활용 내역 관련

AI 활용 내역서는 제출마다 작성해야 한다(공지 6항). 이 문서는 내역서가 아니다. 공지가 요구하는 "AI 제안을 직접 검증하거나 수정한 부분"은 팀원이 실제로 확인한 내용으로 적는다.
