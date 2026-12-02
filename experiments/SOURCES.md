# 외부 데이터 출처와 라이선스

2026-11-25 조교로부터 사전학습 가중치·외부 데이터 사용이 가능하다는 확답을 받음(사용자 전달).
라이선스는 각 공식 페이지 본문에서 직접 확인한 내용이다. 공개 저장소 README와 AI 활용 보고서에 그대로 옮긴다.

| 데이터 | 용도 | 라이선스 | 확인한 곳 | 비고 |
|---|---|---|---|---|
| DEMAND (17개 환경 16 kHz) | 평가용 8곳 + 학습용 9곳 | CC BY 4.0 | Zenodo 1227121 API | 평가용: DWASHING, PRESTO, OMEETING, PCAFETER, STRAFFIC, TCAR, NRIVER, SPSQUARE / 학습용: DKITCHEN, DLIVING, NFIELD, NPARK, OHALLWAY, OOFFICE, PSTATION, TBUS, TMETRO |
| NOISEX-92 `babble` | 평가용 전용(학습 제외) | 명시된 오픈 라이선스 없음 (TNO 저작권, NATO 배포) | SPIB 페이지 | 연구 목적 사용으로 보임. 공개 저장소에는 데이터 자체를 올리지 않는다 |
| NOISEX-92 나머지 14종 | 학습용(긴 원본) | 위와 동일 | SPIB 페이지 | 챌린지 데이터에도 같은 잡음이 이미 쓰임 |
| MUSAN (noise, music) | 학습용 잡음 | CC BY 4.0 | OpenSLR 17 페이지 | 구성 파일별 세부 조건은 미확인 |
| LibriSpeech train-clean-100 | 학습용 깨끗한 음성 | CC BY 4.0 | OpenSLR 12 페이지 | 약간의 배경 잡음이 있을 수 있음 |
| ESC-50 | 학습용 환경음 | CC BY-NC | 저장소 README 배지 | 비영리 조건. 클립별 조건은 미확인 |
| WHAM! noise | 평가용 v4 (테스트 분할만 추출) | CC BY-NC 4.0 | 공식 페이지 | 비영리 조건. 학습에는 쓰지 않음 |
| UrbanSound8K | 평가용 v4 | CC BY-NC (Freesound 클립) | `fetch_test_noise.py` 안내 | 학습 풀(ESC-50)과 겹치는 Freesound ID는 제외 |
| FSDnoisy18k (test) | 평가용 v4 | CC BY / CC0 (Freesound 클립) | `fetch_test_noise.py` 안내 | 학습 풀과 겹치는 Freesound ID는 제외 |
| FSD50K | 평가용 v2 (학습에서 뺀 소리 종류 44개) | 클립마다 다름 | - | 클립별 라이선스는 확인하지 않음 |
| VCTK | 시도했으나 서버가 403 거부 | CC BY 4.0(알려진 값, 미확인) | - | 받지 못함 |
| Hu 비음성 100종 | 시도했으나 Colab에서 403 | 미확인 | - | 사용자가 브라우저로 받아 `colab/external/`에 넣어야 함 |

주의
- BY-NC 데이터로 학습한 가중치를 공개할 때는 비영리(수업 과제) 목적임을 README에 밝힌다.
- 평가셋 오염 방지: 평가용 잡음(babble, DEMAND 8곳)은 어떤 학습에도 쓰지 않는다.
- 데이터 파일 자체는 저장소에 올리지 않는다. 내려받기 스크립트(`fetch_datasets.py`, `fetch_ext_noise.py`)만 둔다.
