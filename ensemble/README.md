# ensemble: MP-SENet(e32) + BiGRU 마스크 앙상블

기존 `main.py`(팀원 BiGRU, 단독)는 그대로 두고, 이 폴더가 두 모델을 합친 추론을 따로 제공한다. 원본 파일은 수정하지 않았다.

## 실행

```bash
pip install -r requirements.txt            # 저장소 루트 것을 그대로 사용 (numpy, scipy, soundfile, pyyaml, torch)
python ensemble/main_ensemble.py --input input --output output            # GPU가 있으면 자동 사용
python ensemble/main_ensemble.py --input input --output output --tta 1    # CPU에서 더 빠르게 (품질은 약간 낮을 수 있음)
```

- `input/*.wav` → `output/`에 같은 파일명, 16 kHz 모노 PCM16, 입력과 같은 표본 수.
- 다운로드·네트워크 접근 없음. 가중치는 저장소 안(`ensemble/weights/e32_g_best`, `weights/gru_v8p2zw80.pt`).
- 한쪽 모델이 실패하면 다른 쪽 출력만, 둘 다 실패하면 입력을 복사한다. 배치는 중단되지 않는다.
- MP-SENet 코드가 학습용 패키지(pesq, joblib, matplotlib)를 import하지만, 없으면 빈 모듈로 대체하므로 설치하지 않아도 된다.

## 방식

1. **A, MP-SENet**: 사전학습 DNS 가중치에서 시작해 챌린지 학습 데이터와 외부 잡음으로 미세조정(ft02, epoch 32, EMA). 시간 이동 TTA 4회.
2. **B, 팀원 BiGRU 마스크**: `configs/submission.yaml` 그대로.
3. **결합**: B의 출력을 A 출력의 RMS에 맞춘 뒤, STFT(512/256, hann) 크기를 기하평균 `sqrt(|A|·|B|)`로 합치고 위상은 A를 쓴다.

## 점수 (PESQ-WB, 16비트 저장 후 계산, A는 TTA 4)

| 평가셋 | 설명 | 클립 | A 단독 | B 단독 | 앙상블 |
|---|---|---|---|---|---|
| validation | 챌린지 검증 | 164 | 3.429 | 3.652 | 3.651 |
| v1 | DEMAND 8곳 + babble, 학습에 없는 잡음 | 164 | 2.997 | 3.183 | 3.179 |
| v2 | FSD50K 학습에 없는 44 클래스, SNR -10~20 | 164 | 3.141 | 3.059 | **3.236** |
| v3 | 합성 잡음 16종, SNR -10~20 | 656 | 3.133 | 3.005 | **3.198** |
| 4개 평균 | | | 3.175 | 3.225 | **3.316** |

- 앙상블은 네 평가셋 모두에서 A보다 높다. 처음 보는 소리(v2, v3)에서는 B보다 +0.177, +0.193 높다.
- 챌린지와 비슷한 잡음(validation, v1)에서는 B 단독과 거의 같다(차이 0.004 이내, 앙상블이 약간 낮음).
- 약점: 단음(음조) 잡음과 SNR -10 dB. 상세는 `experiments/`.
- `main_ensemble.py`로 `input/`→`output/` 전체 경로를 실제 wav로 돌려 검증 164개를 재계산한 값이 3.6505이다. 출력 형식(파일명, 16 kHz, 모노, 표본 수) 불일치는 없었다.

## 학습 설정 (A, ft02)

- 초기값: MP-SENet 사전학습 DNS 가중치 (MIT, `third_party/MP-SENet`)
- seed 1234, 최대 40 epoch 중 32번째 EMA 사용, epoch_size 1296, batch 4, segment 2 s
- lr_g 5e-5 (decay 0.97/epoch), lr_d 2e-4, EMA 0.999, grad clip 10, fp32
- 입력 합성: 챌린지 clean에 챌린지 잡음 또는 외부 잡음(ESC-50, NOISEX-92, DEMAND 학습분)을 섞음. SNR -5~20 dB, 속도 증강, babble 혼합
- 손실: MP-SENet 기본 + PESQ 보조 손실 0.2
- 모델 선택: 검증 PESQ(EMA). 위 외부 평가 잡음(v1~v3)은 학습에 사용하지 않음
- 전체 인자: `experiments/runs/ft02_dns_ext/args.json`

## 출처·라이선스

`experiments/SOURCES.md` 참고. MP-SENet은 MIT.

## AI 활용

학습·평가 스크립트와 이 앙상블 코드는 Claude(Anthropic)의 도움을 받아 작성했다. 자세한 내용은 AI 활용 보고서에 있다.
