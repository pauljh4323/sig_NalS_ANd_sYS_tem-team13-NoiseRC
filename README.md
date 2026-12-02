# 13조 잡음처리반 — 음성 잡음 제거 챌린지 (2차)

| 항목 | 내용 |
|---|---|
| 팀 / 회차 | 13조 잡음처리반 / 2차 챌린지 |
| 제출 브랜치 | `CJY-noise-reduction` (앙상블 추론: `ensemble/main_ensemble.py`) |
| 모델 | **앙상블** = A) MP-SENet(e32, 사전학습 DNS 미세조정) + B) BiGRU 마스크 `gru_v8p2zw80`, STFT 크기 기하평균 50:50 |
| 가중치 | A `ensemble/weights/e32_g_best`, B `weights/gru_v8p2zw80.pt` (설정 `configs/submission.yaml`) |
| Validation | PESQ-WB 3.6503 (164개, `pesq==0.0.4`, `main_ensemble.py`를 wav로 실제 실행해 재계산) |

팀원이 단독으로 제출한 BiGRU(`python main.py`)는 이 저장소에 그대로 들어 있고, 앙상블은 그 위에 `ensemble/`을 추가한 것입니다. 원본 파일(`main.py`, `src/`, `weights/`, `configs/`)은 수정하지 않았습니다.

## 설치

Python 3.12

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 실행

```bash
python ensemble/main_ensemble.py                                   # 앙상블 (input/ → output/)
python ensemble/main_ensemble.py --input <입력 폴더> --output <출력 폴더>
python main.py                                                     # 팀원 BiGRU 단독
```

`input/`의 WAV 파일을 처리해 `output/`에 같은 파일명으로 저장합니다 (16 kHz 모노 PCM16, 입력과 같은 샘플 수, 절대 경로·다운로드 없음).
앙상블은 GPU가 있으면 자동으로 쓰고(TTA 4, 파일당 약 1.2 s), CPU만 있으면 TTA 1로 동작합니다(파일당 약 13 s, 검증 PESQ 3.6487). 자세한 사용법과 처리 시간은 [`ensemble/README.md`](ensemble/README.md)에 있습니다.

## 점수 (PESQ-WB, 16비트 저장 후 계산)

처음 보는 잡음에서 오래 유지되는 모델을 목표로, 학습에 쓰지 않은 잡음으로 평가셋(v1~v4)을 만들어 모델을 골랐습니다. 평가셋 오디오는 올리지 않았고 생성 스크립트와 구성표는 `experiments/`에 있습니다.

| 평가셋 | 설명 | A 단독 | B 단독 | 앙상블 |
|---|---|---|---|---|
| validation | 챌린지 검증 (164) | 3.429 | 3.652 | 3.651 |
| v1 | DEMAND 8곳 + babble (164) | 2.997 | 3.183 | 3.179 |
| v2 | FSD50K 학습에 없는 44 클래스 (164) | 3.141 | 3.059 | **3.236** |
| v3 | 합성 잡음 16종 (656) | 3.133 | 3.005 | **3.198** |
| v4 | 실제 녹음 3개 코퍼스 (600) | 3.003 | 2.985 | **3.120** |
| 5개 평균 | | 3.140 | 3.177 | **3.277** |

챌린지와 비슷한 잡음(validation, v1)에서는 B 단독과 거의 같고, 처음 보는 잡음(v2~v4)에서는 B보다 +0.135 ~ +0.193 높습니다. 히든 테스트셋의 구성은 알 수 없어 어느 쪽에 가까운지 단정하지 못합니다.

## 방식

1. **A, MP-SENet(e32)**: 사전학습 DNS 가중치(MIT)에서 시작해 챌린지 학습 데이터와 외부 잡음(ESC-50, NOISEX-92, DEMAND 학습분)으로 미세조정. PESQ 보조 손실 0.2, EMA, seed 1234, 시간 이동 TTA 4회. 학습 코드 `experiments/scripts/train_mpsenet_ft.py`, 전체 인자 `experiments/runs/ft02_dns_ext/args.json`.
2. **B, BiGRU 마스크(팀원)**: 아래 "B 학습 요약".
3. **결합**: B 출력을 A 출력의 RMS에 맞춘 뒤 STFT(512/256, hann) 크기를 `sqrt(|A|·|B|)`로 합치고 위상은 A를 사용.
4. **작은 입력 보정**: 입력 피크가 0.2 미만(1e-4 초과)이면 피크 0.95로 키워서 추론. 정상 입력은 바뀌지 않습니다.
5. 한쪽 모델이 실패하면 다른 쪽 출력만, 둘 다 실패하면 입력을 복사합니다.

시도 과정과 채택하지 않은 방법은 [`experiments/HISTORY.md`](experiments/HISTORY.md), 외부 데이터 출처와 라이선스는 [`experiments/SOURCES.md`](experiments/SOURCES.md)에 있습니다. BY-NC 조건의 데이터(ESC-50 등)로 학습한 가중치이므로 비영리(수업 과제) 목적으로만 사용합니다.

## B 학습 요약 (팀원 BiGRU, validation PESQ-WB 3.6393 / SNR 1.06 dB)

- 가중치: 미세조정한 두 가중치의 혼합 (WiSE-FT) = 0.2 × `gru_v8p2z3e` (챌린지 train split만 학습) + 0.8 × `gru_v8p2z6a` (`gru_v8p2z3e`를 외부 데이터로 이어 학습), 혼합 후 추가 학습 없음.
- 외부 데이터: `gru_v8p2z6a` 학습에 LibriSpeech train-clean-100 부분 집합 (clean 음성, CC BY 4.0)과 DEMAND / ESC-50 / MUSAN 잡음의 train 분할 (CC BY-SA 3.0 / CC BY-NC 3.0 / CC BY 4.0)을 사용했습니다 (출처·분할·용도: 학습 코드 저장소의 `docs/external_data.md`). B는 사전학습 가중치를 쓰지 않았고 validation은 가중치 선택에만 사용했습니다.
- 손실: 0.2 × cmag (압축 크기 손실) + 0.32 × torch-pesq (미분 가능한 PESQ), 학습에만 사용.
- 증강: 동적 혼합 / 외부 잡음 혼합 (SNR −10 ~ 20 dB), 속도 변환, 무작위 EQ.
- 설정 (`gru_v8p2z6a` 학습, `gru_v8p2z3e`에서 시작): Adam lr 5e-5, batch 16, seed 7, 300 epoch (best 298), Google Colab T4 GPU.
- 선택: 혼합 비율 α = 0.8은 validation과 외부 잡음 dev 세트로만 골랐습니다. 직전 후보 `gru_v8p2z3e` 대비 처음 보는 잡음 평가 세트 +0.233 PESQ, validation −0.014, val_remix −0.005.
- 학습 코드·실험 기록: https://github.com/pauljh4323/SGSYS_13thTeam_nrc

## AI 활용

A와 앙상블의 학습·평가 스크립트와 추론 코드는 Claude(Anthropic)의 도움을 받아 작성했습니다. 자세한 내용은 AI 활용 보고서에 있습니다.
