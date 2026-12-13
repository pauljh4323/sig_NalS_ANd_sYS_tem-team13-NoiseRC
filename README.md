# 13th team — nrc2_3

| 항목 | 내용 |
|---|---|
| 팀 / 회차 | 잡 음 처 리 반 / 2차 챌린지 |
| 제출 버전 | 태그 `sub-20261213` / 커밋 `태그가 가리키는 커밋` |
| 모델 | P2-ens — `gru_v8p2z11a` (BiGRU 극좌표 복소 마스크) + 공개 사전학습 모델 MP-SENet (DNS 체크포인트, MIT)·ZipEnhancer (Apache-2.0)의 출력을 주파수 bin마다 섞는 후처리 CNN 5개 (같은 방법, 학습 seed 2·1·3·4·5)의 출력 복소 STFT 평균. 설정 `configs/submission.yaml`, 가중치 `weights/` 8개 (각 50 MB 미만) |
| Validation | PESQ-WB 3.8575 / SNR −0.02 dB (164개 파일, `pesq==0.0.4`) |
| 처리 시간 | 3 s 파일 483개, CPU 4스레드 약 1.4시간 (파일당 10.3 s × 483; Intel Core i5-1240P 노트북, 2026-12-13 측정; 파일당 MP-SENet 4.5 s, ZipEnhancer 4.1 s, `gru_v8p2z11a` 0.25 s, 후처리 5개 1.5 s, `python main.py --timing`). 같은 노트북이 느렸던 2026-12-09 기준(파일당 약 30 s)이면 약 4시간 |
| 예비 | `python main.py --z11a-only` = `gru_v8p2z11a` 단독 (validation 3.6893 / −0.15 dB) |

## 설치

Python 3.12

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows 명령 프롬프트(cmd)
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/Scripts/activate    # Windows Git Bash (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## 실행

```bash
python main.py
```

`input/`의 WAV 파일을 처리해 `output/`에 같은 파일명으로 저장하며 (출력은 입력과 샘플링 주파수, 채널 수, 샘플 수, WAV 서브타입(16-bit PCM, 24-bit PCM, float 등)이 같습니다; 챌린지 데이터는 16 kHz 모노 16-bit PCM; CPU만 사용, 절대 경로·다운로드 없음), 폴더는 `python main.py --input <입력 폴더> --output <출력 폴더>`로 바꿀 수 있습니다. 모든 모델은 처음에 한 번 읽고 파일을 하나씩 처리합니다 (`--timing`: 모델별 처리 시간 출력).

## 사전학습 모델과 라이선스

- MP-SENet (Lu et al. 2023), https://github.com/yxlu-0102/MP-SENet commit 89932cf, MIT — 코드 `src/nrc/ext/mpsenet/` (`LICENSE`, `SOURCE.md`), 가중치 `weights/mpsenet_dns.pt` (`g_best_dns`, DNS Challenge 데이터로 학습).
- ZipEnhancer (Wang et al. 2025), ModelScope `iic/speech_zipenhancer_ans_multiloss_16k_base`, 코드 modelscope 1.20.1, Apache-2.0 — 코드 `src/nrc/ext/zipenhancer/` (`LICENSE`, `SOURCE.md`), 가중치 `weights/zipenhancer.pt`.
- 두 모델은 고정(추가 학습 없음)이며, 원본 체크포인트의 가중치를 그대로 옮긴 state_dict를 `torch.load(..., weights_only=True)`로 읽습니다. 추론 중 다운로드는 없습니다.

## 학습 요약

- P2 후처리 (`weights/post_p2.pt`, 171,093 파라미터, 우리 코드): 입력과 세 출력(`gru_v8p2z11a`, MP-SENet, ZipEnhancer)의 STFT 로그 크기로 3x3 팽창 Conv2d 9층이 bin마다 softmax 융합 가중치와 이득 (0–2배)을 냅니다.
  손실 = −PESQ (torch-pesq, 학습에만 사용). 데이터 = 챌린지 train 음성 + train 잡음 + 외부 잡음 6개 코퍼스 train_pool로 만든 3 s 혼합 8,000개. Adam 3e-4 → 3e-5 cosine, batch 8, 16,000 step, seed 2, Google Colab GPU.
  체크포인트는 학습에 쓰지 않은 외부 잡음 dev 세트(G_unseen3_dev)로만 골랐습니다 (step 1000). 세 입력 모델은 고정했습니다.
- 선택: 결과를 보기 전에 정한 규칙으로 `gru_v8p2z11a` 대비 처음 보는 잡음 평가 세트 G_unseen3_test +0.280 PESQ (z 26.2), 4개 세트 합산 +0.300 (z 52.2), validation +0.154, val_remix +0.170.
- P2-ens 후처리 5개 (`weights/post_p2.pt` = seed 2, `weights/post_p2_s1.pt`, `weights/post_p2_s3.pt`, `weights/post_p2_s4.pt`, `weights/post_p2_s5.pt`; 각 171,093 파라미터, 0.66 MB): P2와 같은 구조·데이터(혼합 8,000개)·손실·최적화로 seed만 바꿔 학습하고, 각각 G_unseen3_dev로만 체크포인트를 골랐습니다 (seed 1: step 4000, 3: 3000, 4: 1000, 5: 1000).
  추론 때 다섯 CNN의 출력 복소 STFT를 같은 가중치로 평균한 뒤 ISTFT를 한 번 합니다 (앙상블 선택 없음).
- 선택: 결과를 보기 전에 정한 규칙(2026-12-10)으로 P2 대비 G_unseen3_test +0.0234 PESQ (z 5.7), 4개 세트 합산(1,148개) +0.0277 (z 15.2), validation +0.015, val_remix +0.018, G_low +0.021, 입력 레벨 −30–0 dB에서 같은 PESQ.

### `gru_v8p2z11a` (P2의 첫 단계, 예비)

- 가중치: 제출 가중치 `gru_v8p2zw80` (WiSE-FT 혼합 = 0.2 × `gru_v8p2z3e` (챌린지 train split만 학습) + 0.8 × `gru_v8p2z6a` (`gru_v8p2z3e`를 외부 데이터로 이어 학습))의 BiGRU를 hidden 256 → 384로 함수 보존 확장해 외부 데이터로 이어 학습한 `gru_v8p2z7w`를, 다시 hidden 512로 함수 보존 확장해 같은 방법으로 이어 학습한 `gru_v8p2z8w`에, 위상 회전 φ와 크기 보정 g ∈ (0.5, 1.5)를 내는 출력층 두 개(0으로 초기화, 함수 보존)를 더해 극좌표 복소 마스크 M = m · g · e^{jφ}로 바꾸고 같은 방법으로 이어 학습한 `gru_v8p2z9b`를, 외부 잡음 코퍼스를 6개로 넓혀 다시 이어 학습한 `gru_v8p2z10a`에서, 합성 잡음과 잡음 스펙트럼 모양 무작위화를 더해 한 번 더 이어 학습했습니다 (파라미터 9.20M, 35.1 MB).
- 외부 데이터: LibriSpeech train-clean-100 부분 집합 (clean 음성, CC BY 4.0)과 잡음 코퍼스 DEMAND (CC BY-SA 3.0), ESC-50 (CC BY-NC 3.0), MUSAN (CC BY 4.0), WHAM! (CC BY-NC 4.0), UrbanSound8K (CC BY-NC 4.0), FSD50K eval (CC BY 4.0, 클립별 CC0/BY/BY-NC/Sampling+)의 train 분할만 학습에 사용했습니다 (WHAM! / UrbanSound8K / FSD50K는 `gru_v8p2z10a`에서 추가; 출처·분할·용도: 학습 코드 저장소의 `docs/external_data.md`). 합성 잡음은 학습 중 수식으로 생성했습니다 (팀원 브랜치 `CJY-noise-reduction`의 아이디어를 구현). 사전학습 가중치는 쓰지 않았고 validation은 가중치 선택에만 사용했습니다.
- 손실: 0.2 × cmag (압축 크기 손실) + 0.32 × torch-pesq (미분 가능한 PESQ), 학습에만 사용.
- 증강: 동적 혼합 / 외부 잡음 혼합 (SNR −10 ~ 20 dB), 속도 변환, 무작위 EQ, 합성 잡음 (확률 0.15), 잡음 스펙트럼 모양 무작위화 (확률 0.5).
- 설정 (`gru_v8p2z11a` 학습, `gru_v8p2z10a`에서 시작, 외부 잡음 비율 0.6): Adam lr 5e-5, batch 16, seed 17, 최대 300 epoch (102 epoch 조기 종료, best 62), Google Colab T4 GPU.
- 선택: best epoch는 validation과 외부 잡음 dev 세트로만 골랐습니다. 직전 후보 `gru_v8p2z10a` 대비 처음 보는 잡음 평가 세트 3개 합산 +0.018 PESQ (z 4.8), validation −0.003, val_remix −0.003. 합성 바블로 학습한 비교 가중치(`gru_v8p2z11b`)는 dev에서 더 낮았습니다.
