# 아이디어 문서 (CJY-ideas)

- 이 브랜치는 **문서만** 담고 `main`에 병합하지 않는다.
- 코드 경로는 모두 `main`(태그 `sub-20261209`, P2 포함) 기준이다.
- 각 아이디어 파일(`I01`, `I02`, `X01`)은 **AI에게 그대로 붙여넣어** 쓰면 된다. 구조: 배경 / 근거 / 작업 지시 / 확인 방법 / 하지 말 것.

## 아이디어 목록

| ID | 제목 | 우선순위 | 상태 | 기대 이득 | 근거 파일 |
|---|---|---|---|---|---|
| [I01](I01_p2_level_fix.md) | P2 출력 피크 정규화(저장 양자화 손실 제거) | 1 (12-10 제출에 바로 반영 가능) | 검증 완료 | v4 clean 482에서 **+0.036** [+0.028, +0.044] (홀수 +0.041, 짝수 +0.031) | `evidence/i01_p2_level/` |
| [I02](I02_p2prime_candidates.md) | P2′: 후처리 필터에 후보 추가(ft03 등) 재학습 | 3 (낮음) | 단순 융합은 측정 완료(이득 없음), 재학습은 제안 | 불확실, 작을 것으로 본다 [추정]. 파일 단위 오라클 상한 +0.010 ~ +0.022 | `evidence/i02_candidates/` |
| [X01](X01_rejected.md) | 기각된 것과 이유 | - | 기각 | - | `evidence/x01_rejected/` |

## 평가 조건 (모든 수치 공통)
- 평가셋: v4 = WHAM! tt, UrbanSound8K, FSDnoisy18k test의 잡음을 공식 Validation clean 음성에 SNR −10~20 dB로 섞은 600개 중, 팀 학습 풀과 겹치지 않는 **482개**(`evidence/clean_for_team_z10.csv`, `set=v4`, `clean_for_team=True`). 홀수 240 / 짝수 242(v4 인덱스 홀짝).
- 채점: `pesq==0.0.4` 광대역, 16 kHz, `nrc.io.to_pcm16` 방식의 int16 변환 후. 신뢰구간은 짝지은 차이의 부트스트랩 95%(2000회).
- 선택은 홀수로, 확인은 짝수로 했다.
- 측정 환경: Colab(L4, torch 2.14.1), 팀 저장소 `promote/r2-post-p2` 커밋 `44c840a`의 P2. 그 사이 `main`으로 내보낸 코드와 같은 가중치·같은 `p2_fusion` 경로를 쓴다고 보지만, `main` 자체로 다시 돌려 확인하지는 않았다 [추정].
- 우리가 접근하지 못한 것: G_unseen3_test 등 팀원 평가셋. 거기서의 확인은 팀원 몫이다.

## evidence/ 구성
- `i01_p2_level/`: P2 실행(`run_p2.py`), 저장 방식·PCS 비교(`analyze_p2.py`), 클립별 PESQ(`p2_perclip.csv`).
- `i02_candidates/`: 후보 출력 생성·융합 측정 스크립트와 클립별 PESQ(`cands_perclip.csv`), 학습 이력(`ft05_history.csv`, `train01_history.csv`).
- `x01_rejected/`: ZipEnhancer S 단독·PCS 측정 스크립트와 클립별 PESQ.
- 스크립트는 우리 작업 폴더 구조(`results/12_ood_v4/…`)를 가정하므로 그대로 실행되지는 않는다. 수치의 근거 확인용이다. 오디오, npy, 가중치, 외부 데이터는 이 저장소에 넣지 않았다.
