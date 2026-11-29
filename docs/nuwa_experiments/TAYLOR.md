# 1. Taylor Ranking 단독

**Taylor 하나만 실행:** `python -m nuwa.experiments.run_taylor --reference checkpoints/team_horse_base_8702/anchor.pth --out-dir outputs/taylor_new --device cuda:0`.
최종 모델은 `outputs/taylor_new/taylor/edge.pth`입니다. 정확도 평가도 하려면 `--evaluate`를 추가하세요. Activation 대조군과 SKP 학습은 실행하지 않습니다. 환경·입력·세 방법별 전체 옵션은 [단일 방법 실행 안내](RUN_SINGLE.md)를 참고하세요. 아래 `improve` 명령은 기존 두 방법 비교용으로 유지합니다.

기존 Activation 뉴런 선택을 Pose Loss 기반 Taylor 점수로 바꿉니다. 기존 FC2 최소제곱 보정은 그대로 유지합니다. 동일 anchor·MHA·MLP 폭·입력 crop에서 비교합니다.

| 기존 FC2 보정 조건 | Activation AP | Taylor AP |
|---|---:|---:|
| 말 | 83.72 | 84.46 |
| 개 | 65.30 | 75.15 |

위 수치는 2026-11-25 Drive 최종 실험의 validation 결과입니다. 단일 split·anchor 결과이며 GPU 재실행 결과가 아닙니다. 개 anchor는 step 0이 선택됐습니다. 순차 보정 효과는 이 표에 포함하지 않습니다.

## 구현과 실행

- `nuwa/experiments/taylor.py`: 이미지별 `abs(dL/dgate)` 평균으로 뉴런 중요도 계산. 학습 업데이트 없이 중요도를 구합니다.
- `nuwa/experiments/improve.py`: 동일 조건의 Activation/Taylor 비교 실행.
- `nuwa/experiments/data.py`, `ofp.py`, `references.py`, `common.py`: 공통 입력·원본 OFP 연결·reference·출력 관리.
- `configs/nuwa_experiments/`: 실험 설정.
- `notebooks/01_reproduce.ipynb`, `02_improve.ipynb`: 기본 실행 스위치가 꺼진 Colab 노트북.

환경과 입력 배치는 [기존 패키지 설명](README.md)을 참고하세요. `OBSERVED_RESULTS.md`는 더 이른 실험의 기록으로 위 최종 표와 anchor 조건이 다릅니다.

```bash
python -m nuwa.experiments.improve --reference checkpoints/team_horse_base_8702/anchor_reference.json --settings configs/nuwa_experiments/horse_taylor_40.json --out-dir outputs/taylor_new
python -m unittest nuwa.experiments.tests.test_workflow nuwa.experiments.tests.test_numeric -v
```

reference 경로는 실제로 받은 anchor metadata에 맞게 지정하세요. 가중치·데이터는 Git에 포함하지 않습니다. [Drive 작업 폴더](https://drive.google.com/drive/folders/1KID88vA3XSabqar6U4WY2kdZGhI8MpNy)를 참고하세요.

## 병합 순서

세 PR 중 첫 번째입니다. 공통 실험 도구를 포함하므로 순차 보정 PR과 결합 비교 PR보다 먼저 병합합니다. 이번 로컬 검증에서 실행 흐름 14개가 통과했고 실제 autograd 검사 1개는 PyTorch 부재로 생략했습니다. 데이터·GPU 학습·AP 평가는 재실행하지 않았습니다. 팀원의 기존 `main.py`, `nuwa/method` 파일은 변경하지 않습니다.
