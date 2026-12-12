# 아이디어 문서 (CJY-ideas)

- 이 브랜치는 **문서만** 담고 `main`에 병합하지 않는다.
- 코드 경로는 모두 `main`(태그 `sub-20261209`, P2 포함) 기준이다.
- 각 아이디어 파일(`I01` ~ `I16`, `X01`)은 **AI에게 그대로 붙여넣어** 쓰면 된다. 구조: 배경 / 근거 / 작업 지시 / 확인 방법 / 하지 말 것.

## 아이디어 목록

| ID | 제목 | 우선순위 | 상태 | 기대 이득 | 근거 파일 |
|---|---|---|---|---|---|
| [I01](I01_p2_level_fix.md) | P2 출력 피크 정규화(저장 양자화 손실 제거) | 1 (12-10 제출에 바로 반영 가능) | 검증 완료 | v4 clean 482에서 **+0.036** [+0.028, +0.044] (홀수 +0.041, 짝수 +0.031) | `evidence/i01_p2_level/` |
| [I02](I02_p2prime_candidates.md) | P2′: 후처리 필터에 후보 추가(ft03 등) 재학습 | 보류 | **보류**(오라클 상한 +0.022, 단순 융합은 짝수에서 이득 없음) | 작음. 파일 단위 오라클 상한 +0.010 ~ +0.022 | `evidence/i02_candidates/` |
| [I03](I03_p2_error_analysis.md) | P2 오류 분석(SNR·잡음 출처·입력 RMS 구간별 P2 vs z11a) | 2 (진단) | 검증 완료(분석) | 이득 주장 없음. 모든 구간에서 P2 > z11a, 가장 낮은 구간은 SNR −10 / −5 dB | `evidence/i03_error_analysis/` |
| [I04](I04_p2_tta.md) | P2 시간 이동 TTA | 보류 | **기각**(원형 이동은 홀수·짝수 모두 하락), 이음매 없는 변형은 미확정 | 원형 이동 TTA 2 / TTA 4: 홀수 −0.050 / −0.042, 짝수 −0.043 / −0.046. 무음 패딩 TTA 2는 +0.018 [−0.011, +0.058](62개) | `evidence/i04_tta/` |
| [I05](I05_hidden_estimate.md) | 히든셋 추정 점수(v4를 챌린지 SNR 분포로 재가중)와 −10 dB 약점의 중요도 | 2 (진단) | 검증 완료(분석), v5hu(I06)로 보정 갱신 | 히든 예상: v4 재가중 3.49 ~ 3.55 → **v5hu 기준 P2 그대로 약 3.58, 레벨 수정 약 3.59 ~ 3.60**. −10 dB 구간 +0.10 = 히든 +0.003 이하 | `evidence/i05_hidden/` |
| [I06](I06_hu_noise.md) | Hu 비음성 잡음 대응 확인과 v5hu(처음 보는 잡음 평가셋) — 실행 지시는 I07 | 3 | **근거 완료**(Hu 확보, 대응 확인, v5hu 측정, 분할 유지 판단) | v5hu: z11a 3.3247(히든 3.291), P2 레벨 수정 3.6294, P2 히든 예상 약 3.58 ~ 3.60 | `evidence/i06_hu_noise/` |
| [I07](I07_hu_retrain.md) | Hu A를 학습 풀에 넣어 post_p2 재학습 대조 실험(CTRL vs HU) + 팀원용 지시서 | 1 (12-11, 12-12 제출) | **1단계 실험 완료**: Hu 효과 기준 미달, CTRL 이어 학습 자체는 +0.03 (시드 2/3/4 재현, 가중치는 `evidence/i07_hu_retrain/weights/post_p2_ctrl.pt`) | HU − CTRL v5hu 약 +0.007(기준 +0.02 미달), v4 짝수 약 0 / CTRL − 기존 P2 v5hu +0.031, v4 짝수 +0.038 | `evidence/i07_hu_retrain/` |
| [I09](I09_post_ensemble.md) | 후처리 필터 출력 평균(체크포인트·시드) | 1 | **측정 완료** | CTRL 시드 2/3/4 단독 3.658 ~ 3.663, 3개 평균 +0.0017 [−0.005, +0.011]: 이득 없음(기각). CTRL 이어 학습 +0.03이 세 시드에서 재현됨 | `evidence/i09_i12_ideas/` |
| [I10](I10_signflip_tta.md) | 부호 반전 TTA (f(x)와 −f(−x) 평균) | 1 | **기각**(이득 없음) | 최대 +0.0036 [−0.0008, +0.0105], 시간 2배 | `evidence/i09_i12_ideas/` |
| [I11](I11_new_candidates.md) | 새 후보 모델 6종(MossFormerGAN, FRCRN, MossFormer2 48K, SepFormer DNS4, TF-Locoformer DNS, DPDFNet-8) | 3 | **TF-Locoformer만 유망**(K=4 재학습은 I13) | 고정 비중 융합 w=0.04 약 +0.027 [+0.02, +0.035](v5hu), CPU 약 16초/클립 추가 | `evidence/i09_i12_ideas/` |
| [I12](I12_reference_lookup.md) | 기준 잡음 대조(잡음 코퍼스 원본에서 찾아 빼기) | - | **규정 확인 필요, 조교 확인 전 사용 금지** | 측정만: v5hu 평균 PESQ 약 4.27(찾은 비율 100%) | `evidence/i09_i12_ideas/` |
| [I13](I13_k4_locoformer.md) | K=4 후처리 필터 + TF-Locoformer DNS 후보(CTRL에서 이어 재학습) | 1 | **측정 완료, 시간 제한 없음** | v5hu CTRL 2500 3.6625 → **3.777** (+0.114 [+0.096, +0.132], 시드 2/3 동일), v4 짝수 CTRL+TF 융합 대비 +0.057 ~ +0.061. 비용: TF 60 MB, CPU 약 16초/클립 추가 | `evidence/i13_k4_locoformer/` |
| [I14](I14_hu_input_ft.md) | 입력 모델(MP-SENet DNS)을 Hu 잡음으로 미세조정 후 P2에 교체 | 3 | **효과 작음(지시서 기준 "무효")** | v5hu P2 안 Hu − 대조 **+0.009 [+0.007, +0.011]** (단독 +0.018), 기준 +0.02 미달 | `evidence/i14_hu_input_ft/` |
| [I15](I15_k4_postfilter_wide.md) | K=4 후처리 필터를 12,000개·6,000스텝으로 이어 학습하고 폭(ch 64/96/128) 확장, 5번째 후보 3종 | 1 | **측정 완료(ch 96/128은 시드 1개)** | v5hu K=4 3.777 → ch 96 **3.8129** (+0.036 [+0.030, +0.042]), ch 64 두 시드 평균 +0.021, 5번째 후보 +0.001 이하(기각) | `evidence/i15_k4_postfilter_wide/` |
| [I16](I16_eval_noise_in_training.md) | 평가 잡음(Hu B 앞 70%, babble 후반부 앞 70%)을 후처리 학습에 넣고 뒤 30% 시간 분할 점검 세트로 확인 | 1 | **측정 완료(시드 1개, 효과 작음)** | 점검 세트 대조(ch 64) 대비 **+0.016 [+0.009, +0.025]**, v4 짝수 +0.025, babble은 −0.015 | `evidence/i16_eval_noise_in_training/` |
| [X01](X01_rejected.md) | 기각된 것과 이유 | - | 기각 | - | `evidence/x01_rejected/` |

- 보고서·README용 출처 정리(사전학습 모델, 학습 계보, 데이터 라이선스, 참고 문헌, 제출 전 확인 항목): [REPORT_SOURCES.md](REPORT_SOURCES.md)

## 평가 조건 (모든 수치 공통)
- 평가셋: v4 = WHAM! tt, UrbanSound8K, FSDnoisy18k test의 잡음을 공식 Validation clean 음성에 SNR −10~20 dB로 섞은 600개 중, 팀 학습 풀과 겹치지 않는 **482개**(`evidence/clean_for_team_z10.csv`, `set=v4`, `clean_for_team=True`). 홀수 240 / 짝수 242(v4 인덱스 홀짝).
- 채점: `pesq==0.0.4` 광대역, 16 kHz, `nrc.io.to_pcm16` 방식의 int16 변환 후. 신뢰구간은 짝지은 차이의 부트스트랩 95%(2000회).
- 선택은 홀수로, 확인은 짝수로 했다.
- 측정 환경: Colab(L4, torch 2.14.1), 팀 저장소 `promote/r2-post-p2` 커밋 `44c840a`의 P2. 그 사이 `main`으로 내보낸 코드와 같은 가중치·같은 `p2_fusion` 경로를 쓴다고 보지만, `main` 자체로 다시 돌려 확인하지는 않았다 [추정].
- 공개 저장소 `main`의 코드·가중치로 v4 홀수 80개(시드 0 무작위 추출)를 별도로 측정한 결과(P2 그대로 3.379, 레벨 수정 +0.041 ± 0.022)가 개발 저장소 측정과 **일치**한다. 레벨 수정 효과는 홀수 240개의 +0.0409와 같고, 절대 점수는 홀수 240개 평균 3.4316에서 80개 부분집합이 흔들리는 범위(95% 약 3.28 ~ 3.59) 안이다. 이 80개 측정은 사용자가 제공한 값이며 이 세션에서 다시 재현하지는 않았다.
- 로컬 RTX 4050에서 P2는 0.521초/파일(CPU 24~29초)이지만, GPU와 CPU의 PESQ는 v4 홀수 20개에서 3개 파일이 0.07~0.56 어긋났다(PESQ가 어려운 파일에서 불안정). 문서의 P2 점수는 모두 CPU 출력 기준이다(I06).
- 우리가 접근하지 못한 것: G_unseen3_test 등 팀원 평가셋, Hu 비음성 코퍼스 원본(공개 저장소에는 올리지 않는다. Hugging Face `s3prl/Nonspeech`에서 받는다). 거기서의 확인은 팀원 몫이다.

## evidence/ 구성
- `i01_p2_level/`: P2 실행(`run_p2.py`), 저장 방식·PCS 비교(`analyze_p2.py`), 클립별 PESQ(`p2_perclip.csv`).
- `i02_candidates/`: 후보 출력 생성·융합 측정 스크립트와 클립별 PESQ(`cands_perclip.csv`), 학습 이력(`ft05_history.csv`, `train01_history.csv`).
- `i03_error_analysis/`: 구간별 오류 분석 스크립트와 파일별 값(`err_perclip.csv`).
- `i04_tta/`: TTA 측정 스크립트, 파일별 값(`tta_perclip.csv`), 보조 시험 기록(`tta_diagnostics.txt`).
- `i05_hidden/`: SNR 재가중 스크립트와 표(`hidden_tables.md`, `hidden_estimate.json`).
- `i06_hu_noise/`: 챌린지 잡음과 Hu의 대응 확인(`match_hu.py`, `match_per_sample.csv`, `match_tables.md`, `dup_check.*`), 코드 사용 현황(`noise_code_usage.csv`), A/B 분할(`noise_split_AB.csv`), v5hu 제작·측정(`build_v5hu.py`, `run_p2_set.py`, `analyze_v5hu.py`, `v5hu_perclip.csv`, `v5hu_tables.md`), GPU 래퍼와 GPU/CPU 점수 비교(`p2_gpu.py`, `gpu_vs_cpu_perclip.csv`, `pesq_chaos.py`).
- `i07_hu_retrain/`: 재학습 지시서용 보조 파일(Hu 준비 `prepare_hu.py`, A/B 대응표 `hu_unseen_split_map.csv`, v5hu 평가 `eval_post_v5hu.py`, 후보 캐시 제작 `run_cands_set.py`).
- `x01_rejected/`: ZipEnhancer S 단독·PCS 측정 스크립트와 클립별 PESQ.
- 스크립트는 우리 작업 폴더 구조(`results/12_ood_v4/…`)를 가정하므로 그대로 실행되지는 않는다. 수치의 근거 확인용이다. 오디오, npy, 가중치, 외부 데이터는 이 저장소에 넣지 않았다.
