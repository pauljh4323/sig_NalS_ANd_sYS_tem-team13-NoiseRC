# I13. K=4 후처리 필터 + TF-Locoformer DNS 후보 (상태: 측정 완료 — v5hu 3.777, 적용 결정 대기)

## 배경
- I11에서 TF-Locoformer DNS를 학습 없이 고정 비중(w 0.03 ~ 0.05)으로 섞으면 v5hu에서 +0.027이었다. 이 후보를 후처리 필터의 **네 번째 입력**으로 넣고 필터를 다시 학습하면 얼마나 더 오르는지 측정했다.
- 모든 점수는 CPU 출력 → 피크 0.9 정규화 → int16 → `pesq` 0.0.4 WB. 비교 기준은 CTRL 이어 학습 step 2500(`I07`, v5hu 3.6625, v4 짝수 3.4258).

## 근거
- 구성: z11a, MP-SENet DNS, ZipEnhancer, **TF-Locoformer DNS** 4개 후보 → PostFilter(k=4) → 피크 0.9 → int16. 기존 P2는 앞 3개(k=3). 코드는 `src/nrc/models/postfilt.py`(`PostFilter(k, ch=48, dils)`, 입력 채널 `2*(k+1)+1`, 헤드 출력 `1+k`).
- 학습(`evidence/i13_k4_locoformer/train_k4.py`): 팀원 `main`의 원래 `post_p2.pt`에서 시작(2026-12-12 정정: 이전 문구의 "CTRL 이어 학습 가중치에서 시작"은 틀렸다. step 0의 v5hu 3.6296과 저장 텐서가 원래 `post_p2.pt`와 일치한다. CTRL은 혼합 데이터만 썼다). 새 후보의 입력 채널 가중치와 헤드 새 행은 0, 융합 로짓 편향 −6(softmax 가중치가 정확히 0이면 기울기가 없어서). 시작 출력이 K=3과 최대 상대 0.19% 차이. 데이터는 CTRL과 같은 혼합 4000개(clean: 챌린지 train 80% + LibriSpeech 20%, 잡음: 챌린지 train 50% + 외부 풀 50%(fsd50k train, esc50, musan, NOISEX 14종 중 babble 제외, DEMAND train 9곳), SNR 중심 {0,5,10,15} ±2.5 dB, 20%는 U(−5,20)). Adam 1e-4 → 1e-5 코사인, 3000스텝, 배치 8, PESQ 손실(레벨 정규화). 시드 2, 3. T4에서 두 시드 병행 약 63분.
- 평가 잡음(v5hu의 Hu B 목록, babble 후반부, v4 평가 잡음)과 v5hu clean은 학습에 쓰지 않았다.

## 결과
v5hu 400개 (CTRL 2500 대비 짝지은 차이, 부트스트랩 95%):

| 설정 | v5hu | CTRL 2500 대비 |
|---|---|---|
| 기존 P2 + 레벨 보정 | 3.6294 | - |
| CTRL 2500 | 3.6625 | - |
| CTRL + TF 고정 융합(w=0.05) | 3.6897 | +0.027 |
| K=4 시드 2 step 2500 | **3.7770** | **+0.1144 [+0.0957, +0.1324]** |
| K=4 시드 3 step 2500 | **3.7759** | **+0.1133 [+0.0953, +0.1319]** |

스텝별(시드 2 / 시드 3): 500 3.729/3.726, 1000 3.756/3.754, 1500 3.767/3.753, 2000 3.760/3.770, **2500 3.777/3.776**, 3000 3.769/3.767. 1500 이후 평평하다(어느 스텝이든 CTRL 2500보다 +0.09 이상).

v4 짝수 242개(독립 확인): 기존 P2 + 보정 3.3932, CTRL 2500 3.4258, CTRL + TF 융합(w=0.05) 3.4529 → K=4 step 2500 **3.5099 / 3.5134**. 기존 P2 대비 +0.117 / +0.120, CTRL + TF 융합 대비 **+0.057 [+0.040, +0.075] / +0.061 [+0.043, +0.079]**. 즉 고정 융합보다 재학습이 더 낫다.

- 숨김 셋 추정 약 3.74 ~ 3.77 [추정: v5hu P2 3.6166 ↔ 숨김 3.6179이 한 점에서 맞았다는 대리 관계가 유지될 때].

## 작업 지시 (팀원용)
1. TF-Locoformer 코드(`merlresearch/tf-locoformer`, Apache-2.0)와 DNS 체크포인트(`egs2/dns_ins20/enh1/exp/.../valid.loss.ave_5best.pth`, 60 MB, Git LFS)를 받고, README에 출처·라이선스를 적는다. **가중치 처리**: 60 MB는 Git LFS로 올리거나 fp16으로 저장해 크기를 반으로 줄인다. fp16 저장 후 fp32로 로드했을 때 출력과 v5hu PESQ 차이가 0.001 안인지 먼저 확인할 것(이 측정은 아직 하지 않았다).
2. K=4 후처리 가중치로 `weights/post_p2.pt`를 교체한다(`postfilt.load` 형식 `{config(k=4), state, extra}`). 후보 가중치는 이 브랜치의 `docs/ideas/evidence/i13_k4_locoformer/weights/post_k4_seed2_step2500.pt`, `post_k4_seed3_step2500.pt`(각 697,453 B, sha256 앞 16자 d87abf1f86e7c16d / df31bbbad7843110, 우리가 학습한 후처리 필터만이고 TF 가중치는 포함하지 않는다), 선택은 v5hu를 둘로 나눠 한쪽에서 고르고 다른 쪽에서 확인하는 쪽이 안전하다. K=4 가중치가 `post_p2.pt`를 통째로 대체하므로 CTRL 가중치(`I07`)는 필요 없다. 출력 피크 0.9(`I01`)는 적용한다.
3. `main.py` 후보 생성에 TF-Locoformer를 넣는다. 모델 설정: `TFLocoformerSeparator(num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft", n_heads=4, flash_attention=False, ffn_type=["swiglu_conv1d","swiglu_conv1d"], ffn_hidden_dim=[384,384], conv1d_kernel=4, conv1d_shift=1, dropout=0.0, eps=1e-5)`, state_dict 키는 첫 접두어 한 단계를 떼고 `strict=True`. 입력은 정규화 없이 STFT 256/128 Hann으로 넣고 **마스크를 곱하지 않고** 출력 복소 스펙트럼을 그대로 iSTFT(길이는 입력에 맞춘다). 후처리에 넘기는 **후보 순서는 z11a, MP-SENet, ZipEnhancer, TF-Locoformer** (학습과 같아야 한다).
4. **추론 시간**: TF가 CPU 약 16초/클립(병행 측정)이라 현재 후보(약 10 ~ 11초)와 합치면 클립당 약 26초 이상, 483개면 약 3.5시간 이상일 수 있다. 시간 제한 없음.
5. **라이선스**: TF-Locoformer Apache-2.0(위). 학습 외부 풀에 NOISEX-92 14종이 들어 있고 이 라이선스는 아직 확인하지 않았다 [확인 필요]. README 학습 데이터 목록에 적을 것.

## 확인 방법
- 실제 `main.py`를 CPU로 돌려 검증 164개와 v5hu형 소규모 셋을 채점한다(피크 0.9 → int16 → pesq WB). 기대: v5hu에서 CTRL 2500보다 +0.10 안팎.
- `--z11a-only`, 기존 후보 3개의 출력이 바뀌지 않았는지(TF 추가 전과 같은지) 확인한다.
- 클립당 시간을 조용한 CPU에서 4스레드로 잰다.

## 하지 말 것
- 스텝 2500을 v5hu 한 셋에서 골랐다는 점을 숨기고 +0.114를 최종 성능으로 쓰기(두 시드 모두 2500이 최고이고 곡선이 평평해 편향은 작아 보이나 분할 확인을 권한다).
- 후보 순서나 TF 전처리(마스크 곱, 입력 정규화)를 바꾸기: 학습 때와 다르면 점수가 떨어진다.
- 평가 잡음(v5hu B 목록, babble 후반부)을 학습에 쓰기.
- 이 결과를 숨김 셋 보장으로 말하기(추정일 뿐이다).

## 재현
`evidence/i13_k4_locoformer/`: `train_k4.py`, `tf_mix.py`, `tf_run.py`, `k4_chain.sh`, `ideas_lib4.py`, `k4_eval.py`, `k4_v4.py`, 결과 `res/k4_eval.txt`, `res/k4_v4.txt`. TF-Locoformer 가중치(60 MB, Git LFS)는 `evidence/i13_k4_locoformer/weights/tfloco/`에 라이선스·출처와 함께 있다(2026-12-13 추가). npy는 올리지 않았다. 후처리 K=4 가중치 2개(각 0.7 MB)만 `weights/`에 있다.
