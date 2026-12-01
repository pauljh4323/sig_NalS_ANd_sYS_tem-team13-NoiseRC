# 13조 잡음처리반 — 음성 잡음 제거 챌린지 (2차)

| 항목 | 내용 |
|---|---|
| 팀 / 회차 | 13조 잡음처리반 / 2차 챌린지 |
| 제출 버전 | 태그 `sub-20261201` / 커밋 `태그가 가리키는 커밋` |
| 모델 | `gru_v8p2z9b` (BiGRU 극좌표 복소 마스크, hidden 512) — 가중치 `weights/gru_v8p2z9b.pt`, 설정 `configs/submission.yaml` |
| Validation | PESQ-WB 3.6819 / SNR 0.55 dB (164개 파일, `pesq==0.0.4`) |

## 설치

Python 3.12

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 실행

```bash
python main.py
```

`input/`의 WAV 파일을 처리해 `output/`에 같은 파일명으로 저장하며 (16 kHz 모노, 입력과 같은 샘플 수, CPU만 사용, 절대 경로·다운로드 없음), 폴더는 `python main.py --input <입력 폴더> --output <출력 폴더>`로 바꿀 수 있습니다.

## 학습 요약

- 가중치: 제출 가중치 `gru_v8p2zw80` (WiSE-FT 혼합 = 0.2 × `gru_v8p2z3e` (챌린지 train split만 학습) + 0.8 × `gru_v8p2z6a` (`gru_v8p2z3e`를 외부 데이터로 이어 학습))의 BiGRU를 hidden 256 → 384로 함수 보존 확장해 외부 데이터로 이어 학습한 `gru_v8p2z7w`를, 다시 hidden 512로 함수 보존 확장해 같은 방법으로 이어 학습한 `gru_v8p2z8w`에, 위상 회전 φ와 크기 보정 g ∈ (0.5, 1.5)를 내는 출력층 두 개(0으로 초기화, 함수 보존)를 더해 극좌표 복소 마스크 M = m · g · e^{jφ}로 바꾸고 같은 방법으로 이어 학습했습니다 (파라미터 9.20M, 35.1 MB).
- 외부 데이터: `gru_v8p2z6a`, `gru_v8p2z7w`, `gru_v8p2z8w`, `gru_v8p2z9b` 학습에 LibriSpeech train-clean-100 부분 집합 (clean 음성, CC BY 4.0)과 DEMAND / ESC-50 / MUSAN 잡음의 train 분할 (CC BY-SA 3.0 / CC BY-NC 3.0 / CC BY 4.0)을 사용했습니다 (출처·분할·용도: 학습 코드 저장소의 `docs/external_data.md`). 사전학습 가중치는 쓰지 않았고 validation은 가중치 선택에만 사용했습니다.
- 손실: 0.2 × cmag (압축 크기 손실) + 0.32 × torch-pesq (미분 가능한 PESQ), 학습에만 사용.
- 증강: 동적 혼합 / 외부 잡음 혼합 (SNR −10 ~ 20 dB), 속도 변환, 무작위 EQ.
- 설정 (`gru_v8p2z9b` 학습, 출력층을 더한 `gru_v8p2z8w`에서 시작): Adam lr 5e-5, batch 16, seed 14, 최대 300 epoch (146 epoch 조기 종료, best 106), Google Colab T4 GPU.
- 선택: best epoch는 validation과 외부 잡음 dev 세트로만 골랐습니다. 직전 후보 `gru_v8p2z8w` 대비 처음 보는 잡음 평가 세트 +0.029 PESQ (z 5.2), validation +0.051, val_remix +0.044. 위상 출력층만 더한 비교 가중치(`gru_v8p2z9a`)는 모든 세트에서 더 낮았습니다.
