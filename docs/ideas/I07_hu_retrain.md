# I07. Hu 잡음으로 P2 후처리 필터 재학습 지시서 (상태: 1단계 대조 실험 완료 — Hu 효과 기준 미달, 이어 학습 자체는 +0.03 — 이어 학습 가중치 `evidence/i07_hu_retrain/weights/post_p2_ctrl.pt`(693,805 B, sha256 d569ad46dae7cdf0…)를 쓰고 출력 피크 0.9(I01)를 더하면 실제 `main.py` CPU 실행에서 v5hu 3.6589 vs 현재 제출 3.6165, 짝지은 +0.0424 [+0.031, +0.054], validation 3.8970 vs 3.8430, 이어 학습은 시드 2/3/4에서 재현됨(I09))

> 대상: 개발 저장소 `SGSYS_13thTeam_nrc`의 `exp/r2-post`(후처리 필터 학습)를 이어서 쓰는 팀원 AI. 이 파일의 지시는 아래 근거에서 나온 것이고, 코드 위치는 우리가 `exp/r2-post`에서 직접 읽은 것이다. **읽지 못한 부분은 [확인 필요]로 표시했으니 실제 코드를 보고 맞춰라.**

## 근거
1. **챌린지 Nonspeech 잡음은 Hu 100종 그대로다.** 챌린지 train과 validation의 Nonspeech 샘플 1,018개에서 `noisy − clean`으로 잡음을 분리해 Hu 101개 파일과 정규화 상호상관(모든 시작 위치 탐색)을 구한 결과 **1,014 / 1,018개(99.6%)에서 코드 번호 = Hu 번호**, 상관 중앙값 **1.000**(최저 0.950)이다. 나머지 4개는 코퍼스 안에서 n56과 n58이 같은 음원이라 생긴 동점이다. (`I06`, `evidence/i06_hu_noise/match_*`)
2. **학습셋에 없는 잡음이 27종이다**: Hu 26개(N001~N017 crowd_noise 17, N083~N085 cough, N087 snore, N089~N090 click, N091~N092 yawn, N093 cry) + NOISEX-92 `babble`. 학습에 있는 것은 Hu 74종 + NOISEX 14종이다.
3. **학습에 없는 잡음으로 만든 평가셋 v5hu(400개, 챌린지 SNR 분포)가 히든을 잘 근사한다.** z11a가 v5hu에서 3.3247로 히든(3.291)과 **+0.034** 차이다. 같은 비교에서 v4 단순 평균은 −0.160, v4를 챌린지 SNR로 재가중하면 +0.278이다. P2는 v5hu에서 그대로 3.6165, 레벨 수정(I01) 3.6294(레벨 수정 효과 +0.0128 [+0.0088, +0.0173])다. 한 점(z11a) 보정으로 **P2 + 레벨 수정의 히든 예상은 약 3.58 ~ 3.60**이다 [추정, ±0.05].
4. 따라서 히든셋이 v4보다 어려운 이유는 SNR보다 **처음 보는 잡음**일 가능성이 높다 [추정]. 이 가설을 직접 겨냥하는 학습이 이 지시서다. 이득은 아직 측정하지 않았다.
5. **v5hu 분할은 다시 나누지 않았다**(2026-12-10 판단, 근거 `analysis/v5_hu.md`): B의 crowd_noise 61%는 학습에 없는 Hu 26개 중 17개(65%)가 crowd_noise인 구성과 같고, 카테고리를 같은 비중으로 평균해도 P2 레벨 수정 3.6222(클립 평균 3.6294)로 거의 같다. 단, 평가할 때는 **클립 평균과 카테고리 균형 평균을 둘 다** 낸다.


## 실험 결과 (2026-12-10, 우리가 먼저 돌린 1단계 대조 실험) — 먼저 읽을 것
- 같은 설정으로 **CTRL**(Hu 없음)과 **HU**(Hu A 30%) 두 런을 각각 3,000스텝 학습(post_p2 초기화, PESQ 손실)해 v5hu(B 잡음)와 v4 짝수 242개에서 CPU로 채점했다. 상세 `docs/ideas/evidence/i07_hu_retrain/hu_retrain_exp.md`.
- **HU − CTRL: v5hu +0.0074 [-0.0002, +0.0181](스텝 2000/2500/3000 평균), v4 짝수 약 0 (−0.008 ~ +0.010). 기준 +0.02 미달 → "Hu 재학습 유효"로 판정하지 않는다.** 이득은 0 dB에 몰렸다(+0.04).
- **CTRL(Hu 없음) 이어 학습만으로 기존 P2 + 레벨 수정 대비 v5hu +0.0306 [+0.0206, +0.0387], v4 짝수 +0.0382 [+0.0251, +0.0521]** (스텝 3000). 한 번의 실행이며 히든 효과는 모른다.
- 아래 "작업 지시"의 1단계는 **우리가 이미 한 것**이다. 팀원이 할 일은 (a) CTRL 방식 이어 학습이 재현되는지(다른 시드, 팀 파이프라인 `r2_post_data.py`/`train_post.py`) 확인, (b) 2단계(Hu 전체)는 이득 상한이 작아 **권하지 않는다**(아래 조건 참고)이다.
- 우리 쪽 재현 코드: `evidence/i07_hu_retrain/`(혼합 생성 `make_mix.py`, 후보 `gen_cands_gpu.py`, 학습 `train_hu.py`, 평가 `eval_ckpts.py`). 체크포인트는 드라이브 `share_for_teammate/hu_retrain/`.

## 준비물 (우리가 만들어 둔 것)
- **v5hu 평가셋**(구글 드라이브 `share_for_teammate/v5hu/`, 공개 저장소에는 없다): `noisy/`, `clean/`(16 kHz mono int16 wav 400쌍), `v5hu.npz`, `samples.csv`(SNR, 잡음 그룹, clean 구간), `noise_split_AB.csv`, **CPU 후보 캐시** `v5hu_cands_cpu.npy`(z11a, MP-SENet DNS, ZipEnhancer base 출력을 후처리 필터 입력 그대로 저장), `v5hu_baseline_perclip.csv`(현재 P2 + 레벨 수정 파일별 PESQ), 평가 스크립트 `eval_ckpts.py`, Hu 준비 스크립트 `prepare_hu.py`.
- **Hu 받기**: `pip install -U huggingface_hub` 후 `hf download s3prl/Nonspeech --repo-type dataset --local-dir <HU_RAW>`. wav 101개, 20 kHz 모노 16비트, 12 MB. n88이 `click/`와 `laugh/`에 같은 음원으로 두 번 들어 있다(`click/`만 쓴다). 공개 저장소에는 올리지 않는다.
- **Hu 번호 ↔ noise_code 대응표**: Hu 파일 `n<k>` = 챌린지 `noise_code` `N<k를 3자리로>`(예: n7 = N007). `evidence/i06_hu_noise/noise_code_usage.csv`(100종 전체, 학습 포함 여부, 검증 상관), `evidence/i07_hu_retrain/hu_unseen_split_map.csv`(학습에 없는 26개 + babble의 A/B).
- **A/B 목록**(시드 20261210, Hu 폴더별 층화, 동일 음원 n7 = n9는 같은 쪽):
  - **A(1단계 학습용)**: crowd_noise n2, n4, n5, n6, n12, n13, n14, n16 / cough n83, n84 / click n90 / snore n87 / yawn n92 / NOISEX babble 앞쪽 절반.
  - **B(v5hu 평가 전용, 1단계에서 학습 금지)**: crowd_noise n1, n3, n7, n8, n9, n10, n11, n15, n17 / cough n85 / click n89 / cry n93 / yawn n91 / NOISEX babble 뒤쪽 절반.
  - NOISEX babble은 `http://spib.linse.ufsc.br/data/noise/babble.mat`(19.98 kHz). 라이선스가 명시되어 있지 않으므로 README에 연구·수업 목적과 출처를 적고, 데이터 자체는 저장소에 올리지 않는다.

## 작업 지시

### 0단계: 데이터 준비 (약 30분)
1. `python prepare_hu.py <HU_RAW> noise_split_AB.csv <OUT> babble.mat`를 실행한다. 결과: `<OUT>/data_ext/hu/<폴더>/n<번호>.wav`(16 kHz 리샘플, 학습에 없는 26개 + `hu/babble/babble_A.wav`, `babble_B.wav`), `splits/gen/hu_train_pool_A.txt`(1단계, 14줄), `splits/gen/hu_train_pool_AB.txt`(2단계, 28줄). 줄 형식은 `splits/gen/esc50_train_pool.txt`와 같다(`hu/<폴더>/n<번호>.wav`). 우리 쪽에서 실행해 26 + 2개 wav가 만들어지는 것을 확인했다.
2. `<OUT>/data_ext/hu/`를 개발 저장소의 `data_ext/`에 넣고 `splits/gen/hu_train_pool_A.txt`를 `splits/gen/hu_train_pool.txt`로 복사한다.

### 1단계: 검증 (12-11 제출용)
1. **외부 잡음 풀에 Hu A 추가**. 우리가 `exp/r2-post`에서 확인한 구조: `scripts/gen/build_ext_package.py`가 `splits/gen/<코퍼스>_train_pool.txt`에서 `noise_pool/`(int16 샤드 + `index.csv`)을 만들고(`CORPORA_SETS = {"old", "z10", "all"}`, `nrc.data.extpool.CORPORA`), `scripts/r2_post_data.py`의 `EXT_MIX["corpora"]`가 `["demand", "esc50", "musan", "wham", "us8k", "fsd50k"]`다(`p_ext_noise` 0.6, SNR U(−5, 15) dB, 시드 20261207).
   - `extpool.CORPORA`에 `"hu"`를 추가하고, `CORPORA_SETS`에 z10 + `("hu",)`인 항목(예: `"z13a"`)을 만들고, `EXT_MIX["corpora"]`에 `"hu"`를 넣는다. 패키지를 새 이름(예: `nrc_ext_z13a`)으로 만든다.
   - **Hu A는 파일이 14개(Hu 13개 30초 + babble 반쪽 118초, 합 약 2.5분)라 다른 코퍼스(수 시간)와 같은 비율로 섞으면 거의 뽑히지 않는다.** 외부 잡음 샘플 중 Hu A가 약 10 ~ 15%가 되도록 코퍼스 가중치(또는 `hu` 전용 확률)를 정하고 그 값을 기록한다. 이 값은 검증되지 않은 제안이다. 시간이 되면 5%와 15%를 비교한다. 코퍼스 선택 방식(균등인지, 시간 비례인지)은 `nrc.data.remix` / `extpool.py`를 읽어 맞춘다 [확인 필요].
   - Hu 파일은 짧다(0.9 ~ 8.8초). 3초 구간은 챌린지와 같은 방식(원형 반복 + 무작위 시작 위치)으로 잘라 쓴다.
2. **혼합 캐시 재생성**: 새 패키지로 `python scripts/r2_post_data.py --stage mix ...`, `--stage zip ...`를 돌려 8000 혼합을 만든다(출력 폴더는 새 이름). 다른 설정은 그대로 둔다.
3. **재학습**: `python scripts/train_post.py --config configs/post/p2.yaml --cache <새 캐시> --dev <nrc_post dev> --ckpt-dir <새 폴더>`. 두 가지 중 하나를 고른다.
   - (a) 처음부터: `steps 16000`, `eval_every 1000`, 기존 최적은 약 step 1000이었으므로 체크포인트마다 저장한다.
   - (b) `post_p2`에서 이어서(권장, 시간이 짧다): 학습률을 낮추고(예: 1e-4 → 1e-5) 3000스텝. `train_post.py`가 초기 가중치 인자를 받는지는 읽지 못했다 [확인 필요]. 없으면 `weights/post_p2.pt`를 `last.pt` 형식으로 감싸 `--resume`에 쓴다.
   - 기존 선택용 `gen_unseen3_dev`, `validation` 평가는 그대로 돌린다(학습에는 쓰지 않는다).
4. **선택(v5hu)**: 체크포인트마다 `python eval_ckpts.py <repo> <v5hu_int16.npy> <v5hu_cands_cpu.npy> <v5hu_baseline_perclip.csv> <out.csv> <workers> <체크포인트.pt ...>`를 실행한다(후보 캐시를 쓰므로 한 체크포인트당 수 분). 출력은 레벨 수정(피크 0.9 → int16) 후 `pesq==0.0.4` 광대역, **CPU 출력**이다. v5hu **클립 평균**이 가장 높은 체크포인트를 고른다. 카테고리 균형 평균과 카테고리별 차이도 기록한다.
5. **확인(v4 짝수)**: 고른 체크포인트로 v4 clean 482개 중 짝수 242개를 **P2 전체 파이프라인의 CPU 출력**으로 채점해 현재 P2(레벨 수정)와 짝지은 차이와 95% CI를 낸다. 노트북 CPU로는 242개 × 27.9초 ≈ 1.9시간이므로 Colab CPU(12 vCPU, 조각 6개)에서 약 15 ~ 20분이다. `evidence/i01_p2_level/analyze_p2.py`, `evidence/i06_hu_noise/run_p2_set.py`가 조각 실행과 채점의 예다.
6. (선택) z11a도 같은 잡음 풀로 짧게 이어 학습한 버전을 만들어 비교한다. z11a 가중치가 바뀌면 후보 캐시 전체와 P2를 다시 만들어야 하므로 시간이 남을 때만 한다.
7. **통과하면** 레벨 수정(I01)을 포함한 `p2_fusion`과 새 `post_p2.pt`로 팀 제출물을 만든다.

### 2단계: 최종 (12-12 제출용)
- **조건(우리 실험에서는 HU − CTRL 기준 미달이라 현재 충족 안 됨)**: 1단계에서 v5hu 클립 평균의 **HU − CTRL** 짝지은 차이가 **+0.02 이상이고 95% CI 하한이 0보다 위**이며, v4 짝수에서 하락이 없을 것(95% CI 하한 > −0.01).
- **할 일**: 같은 설정과 같은 스텝 수(1단계에서 고른 값 고정, 더 이상 v5hu로 선택하지 않는다)로 `splits/gen/hu_train_pool_AB.txt`(Hu A + B 26개 + babble 두 쪽 모두)를 넣어 캐시를 다시 만들고 재학습한다. 이 모델을 팀 제출물에 쓴다.
- **주의**: 이 단계에서 v5hu는 학습에 들어갔으므로 **평가에 쓸 수 없다.** 확인은 v4 짝수(1단계 모델과 비교해 하락 없음), `validation` 164개, `gen_unseen3_dev`로 한다. 제출 전에 `scripts/e2e_check.py` 등 기존 점검을 CPU로 통과시킨다.

### 최종 평가와 선택은 반드시 CPU 추론 출력으로
GPU 출력은 CPU 출력과 완전히 같지 않고, PESQ가 어려운 파일에서 매우 불안정하다. v4 홀수 20개에서 GPU와 CPU의 P2 PESQ가 0.001 이내인 파일은 16개(레벨 수정 기준)였고, **3개 파일이 크게 어긋났다**(`evidence/i06_hu_noise/gpu_vs_cpu_perclip.csv`):

| v4 인덱스 | 항목 | CPU | GPU | 파형 최대 절대 차이 |
|---|---|---|---|---|
| 9 | 그대로 | 3.0096 | 3.0803 (+0.071) | 3e-4 |
| 21 | 그대로 / 레벨 수정 | 1.6882 / 1.2803 | 1.2820 (−0.406) / 1.5165 (+0.236) | 1e-4 |
| 35 | 레벨 수정 | 1.4192 | 1.9778 (+0.559) | 4e-5 |

인덱스 21은 CPU 출력 하나만으로도 레벨만 다른 두 저장본이 0.41 차이를 보인다(PESQ 불안정). 이 3개를 뺀 나머지 17개의 최대 차이는 0.012다. **GPU는 후보 캐시와 혼합 생성에만 쓰고, 점수와 선택은 CPU 출력으로 한다.**

## 필요한 시간 추정 (12-11 / 12-12)
| 단계 | 작업 | 시간 | 근거 |
|---|---|---|---|
| 0 | Hu 받기, 리샘플, 목록, 패키지 재빌드 | 약 30 ~ 60분 | 12 MB, 우리 쪽 `prepare_hu.py` 실행 확인 / 패키지 빌드는 [추정] |
| 1 | 혼합 캐시 8000개(z11a + MP-SENet DNS + Zip) | 약 1 ~ 2시간 | 우리 로컬 GPU에서 후보 3개 계산 0.5 ~ 0.9초/클립 → 8000개 1.1 ~ 2시간, Colab L4는 더 짧을 것 [추정] |
| 1 | 학습 | (b) 3000스텝 약 18분, (a) 16000스텝 약 96분 | 측정 0.28초/스텝 + PESQ 손실 0.083초(배치 8) |
| 1 | 선택(v5hu, 후보 캐시) | 체크포인트당 수 분 | 후처리 필터 + PESQ 400개 [추정] |
| 1 | 확인(v4 짝수 242개, P2 전체 CPU) | Colab 12 vCPU 약 15 ~ 20분 / 노트북 CPU 약 1.9시간 | 클립당 24 ~ 29초(조각 6개), 노트북 27.9초/파일 |
| **합계 (12-11 제출)** | | **약 3 ~ 5시간** | 캐시와 학습 방식에 따라 |
| 2 | 캐시 재생성 + 재학습(고정 스텝) | 약 1.5 ~ 3.5시간 | 위와 같음 |
| 2 | v4 짝수 + validation 확인, e2e 점검 | 약 1 ~ 2시간 | validation 164개 CPU 1.3시간(노트북) |
| **합계 (12-12 제출)** | | **약 3 ~ 6시간** | 제출은 하루 1회이므로 12-11, 12-12 각각 1회 |

챌린지 마감은 12-13이다. 1단계가 12-11 낮에 끝나지 않으면 2단계를 12-12 제출로 합쳐 **1단계 결과 없이 2단계만 하는 것은 권하지 않는다**(검증 없이 B까지 학습하면 v5hu를 쓸 수 없다).

## 확인 방법 (통과 기준)
- 1단계: v5hu 클립 평균 짝지은 차이 **≥ +0.02, 95% CI 하한 > 0**, 카테고리 중 신뢰구간 상한이 0 미만인 곳이 없을 것, v4 짝수 하락 없음(CI 하한 > −0.01). 16개 안팎의 체크포인트 중 고르는 승자의 저주를 감안해 +0.01이 아니라 +0.02를 기준으로 했다.
- 2단계: 1단계 모델 대비 v4 짝수 하락 없음, `validation` 하락 없음, e2e 통과.

## 하지 말 것
- **B(평가 전용 Hu 파일 13개와 babble 뒤쪽 절반)를 1단계 학습에 쓰기.** v5hu 자체가 못 쓰게 된다. n7과 n9는 같은 음원이므로 한쪽만 A에 넣지 않는다(둘 다 B).
- **v4만 보고 선택하기**(v4는 학습에 없는 잡음 평가가 아니고 히든보다 +0.28 낙관적이다).
- **GPU 출력으로 최종 판정하기**(위 3건 참고).
- 2단계에서 v5hu로 체크포인트를 고르기(학습에 들어갔다).
- Hu 원본과 혼합 npy, babble 원본을 공개 저장소에 올리기.
- Hu가 히든셋의 출처라고 단정하기. 챌린지 잡음이 Hu인 것은 확인했지만 히든셋 구성은 모른다 [추정].
- 이 문서의 히든 예상(3.58 ~ 3.60)이나 재학습 이득을 약속으로 쓰기. 재학습 이득은 측정되지 않았다.
