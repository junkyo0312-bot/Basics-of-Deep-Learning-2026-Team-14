# NuWa OFP 실험 인계

새로운 실행에는 [단일 방법 실행 안내](RUN_SINGLE.md)를 먼저 보세요. `run_taylor`, `run_sequential`, `run_combined`는 과거 결과 폴더 없이 anchor에서 원하는 모델 하나만 만듭니다. `--evaluate`로 평가를 추가하고 `--dry-run`으로 입력과 계획을 확인할 수 있습니다. 아래 네 조합 명령은 2026-11-25 기록의 재구성용입니다.

2026-11-25 Colab/Drive 작업물을 팀 저장소의 `4b5d2ae` 위에 추가했습니다. 로컬 DEEP 폴더는 비교용 원본입니다. 기존 `main.py`와 `nuwa/method`는 변경하지 않아 11월 27일의 `--checkpoint` 버그 수정이 유지됩니다.

## 먼저 볼 파일

- [팀원에게 제출한 실험 요약](NuWa_OFP_Experiment_Summary.md)
- [말 최종 결과](results/horse/comparison/comparison.md)
- [개 최종 결과](results/dog/comparison/comparison.md)
- [Drive 원본·해시·변환 기록](DRIVE_SOURCES.json)
- [Colab 실행 노트북](../../notebooks/03_ofp_four_way.ipynb)

| 조건 | 말 AP | 개 AP |
|---|---:|---:|
| Baseline | 85.06 | 80.36 |
| SKP anchor | 87.02 | 79.81 |
| Activation + 기존 FC2 | 83.72 | 65.30 |
| Activation + 순차 FC2 | 84.75 | 65.93 |
| Taylor + 기존 FC2 | 84.46 | 75.15 |
| Taylor + 순차 FC2 | 84.46 | 75.00 |

모든 압축 모델은 52.51M 파라미터·약 11.11 GMACs·40.05% MAC 감소입니다. 단일 split/anchor의 validation 비교이며 개 anchor는 10,000 update 완료 후에도 step 0이 선택됐습니다. 세부 한계는 제출 요약에 적었습니다. 이 문서의 수치는 저장된 결과이며, 이번 업로드 준비 중 GPU에서 재실행한 수치가 아닙니다.

## 코드 구성과 보존 범위

`nuwa/experiments/`의 Taylor·고정 crop·기존 FC2 비교 모듈과 설정 JSON은 Drive 파일을 가져왔습니다. `sequential_activation.py`, `horse_four_way.py`, `dog_four_way.py`는 각 완료 실험의 `notebook_code.txt`를 모듈로 옮긴 것입니다. 계산 구현은 유지하고 마지막 자동 실행만 인자가 명시된 `main()`으로 바꿨습니다. 원문은 `results/*/notebook_code.txt`에 보존했습니다. CLI는 원래 노트북처럼 새 결과 폴더에 해당 원문도 저장하여 후속 단계의 코드 해시 검사가 가능하도록 합니다.

`notebooks/archive/01_colab_work_history.ipynb`는 실제 작업 이력입니다. 출력·실행 메타데이터·빈 셀을 제거했습니다. 중간 시도가 섞여 있으므로 전체 실행용이 아닙니다. `02_improve.ipynb`는 초기 Activation/Taylor global 비교용이고, 최종 네 조합 실행은 `03_ofp_four_way.ipynb`를 사용합니다.

초기 패키지 설명인 [README](README.md), [관찰 결과](OBSERVED_RESULTS.md), [당시 검증 기록](VALIDATION.md)은 역사 자료입니다. 초기 README의 “순차 보정 없음”은 초기 `improve.py`에 대한 설명이며 이번에 추가한 순차 실행 모듈에는 해당하지 않습니다. 최종 결과 판단에는 이 문서와 제출 요약을 우선하세요.

## 외부 자료 준비

[작업 Drive 폴더](https://drive.google.com/drive/folders/1KID88vA3XSabqar6U4WY2kdZGhI8MpNy)의 `Basics-of-Deep-Learning-2026-Team-14-main`이 Colab 프로젝트 root였습니다. Drive 원본과 공유 권한은 이번 작업에서 변경하지 않았습니다. 팀원 계정으로 링크가 열리는지 확인하고 접근이 필요한 자료를 공유하세요.

GitHub에는 코드·설정·결과표·보정 보고서·로그만 포함합니다. 다음 자료는 Drive에서 별도로 준비합니다.

| 프로젝트 내 위치 | 자료 |
|---|---|
| `data/ap-10k/data`, `data/ap-10k/annotations` | AP-10K 이미지와 공식 annotation |
| `checkpoints/split_base/ap10k.pth` | AP-10K 작업용으로 split한 baseline. 원본 ViTPose++ 전체 가중치와 구분 |
| `checkpoints/team_horse_base_8702` | 말 팀원 anchor 및 연결된 metadata |
| `outputs/improvement/team_anchor8702_activation_vs_taylor_40pct_20261125_080706_084358` | 말 중요도 선택을 수행한 원본 global 실험 |
| `outputs/sequential/team_anchor8702_activation_40pct_20261125_102249_835711` | 말 Activation global/sequential 모델·crop tensor |
| `outputs/sequential/team_anchor8702_four_way_40pct_20261125_104717_782105` | 말 최종 네 조합 결과 |
| `outputs/dog_experiments/dog_seed42_40pct_20261125_111519_553450` | 개 SKP부터 최종 네 조합까지의 결과 |

[말 Activation 선행 실험](https://drive.google.com/drive/folders/10n7jIzYxbV8duuF6Rlzeb8oCmSZ7h1MQ), [말 최종 실험](https://drive.google.com/drive/folders/1L43C50cWQGcHpBo9YKH7y3LWmZ53aLaB), [개 최종 실험](https://drive.google.com/drive/folders/1URFLL0AfaALQssDsaj_KOFv08YivhG0m).

저장된 JSON의 `/content/drive/...` 경로는 원래 실행 위치를 나타냅니다. 결과를 다시 평가하거나 중간 모델을 재사용하려면 해당 디렉터리 구조를 복구해야 합니다. `docs/.../results`는 검토용 소형 기록이며 `.pth`·`.pt`가 없으므로 모델 실험 폴더를 대신하지 않습니다. 경로만 임의 치환해서 해시·입력 검사를 우회하지 마세요.

## 실행

서버는 루트의 SETUP.md 환경을 사용합니다. Colab은 GPU 런타임에서 `03_ofp_four_way.ipynb`의 설치 셀을 사용합니다. 전용 Python 3.9 + PyTorch 1.11/cu113 + MMCV 1.4.8 환경입니다. 모든 명령은 프로젝트 root에서 실행하고 새 출력 디렉터리를 사용하세요.

개는 아래 명령으로 SKP부터 네 조합까지 새로 실행합니다. horse-context에서는 baseline/config/data_root/threads만 읽으므로 저장소의 소형 설정 기록을 지정할 수 있습니다.

```bash
python -m nuwa.experiments.dog_four_way --out-dir outputs/dog_new --horse-context docs/nuwa_experiments/results/horse_activation
```

말의 최종 네 조합은 저장된 Activation 두 모델과 crop을 재사용합니다. 위 표의 global 실험과 Activation 선행 실험을 모두 복구해야 합니다. 실제 tensor·모델·구조·뉴런 선택 해시를 검사하며, SKP와 중요도 계산은 다시 하지 않습니다.

```bash
python -m nuwa.experiments.horse_four_way --base-run outputs/sequential/team_anchor8702_activation_40pct_20261125_102249_835711 --out-dir outputs/horse_four_new
```

Activation 순차 비교 단계만 다시 실행하려면 다음 명령을 사용합니다. 원본 global 실험의 모델·reference가 필요합니다. 이 명령은 새 crop을 수집하고 대조군을 다시 만듭니다. **기존 최종 네 조합의 준비 폴더를 대체하는 명령은 아닙니다.** 최종 Taylor 코드는 원래 ranking 입력 해시까지 확인하므로, 새 upstream 실험을 임의로 연결하면 일치 검사가 실패할 수 있습니다.

```bash
python -m nuwa.experiments.sequential_activation --from-run outputs/improvement/team_anchor8702_activation_vs_taylor_40pct_20261125_080706_084358 --out-dir outputs/horse_activation_new --device cuda:0
```

초기 global 비교를 새로 수행하는 방법은 [초기 패키지 README](README.md)를 참고하세요. 이번 인계는 저장된 실제 실행의 코드·조건·결과를 보존하는 작업이며 말 실험을 독립적인 새 학습 파이프라인으로 재설계하지 않았습니다.

## 이번 업로드 준비 중 검증

- Drive에서 받은 실험 Python 22개가 개 최종 실행의 source SHA-256과 일치했습니다.
- 실행 흐름 테스트 14개 통과. PyTorch가 없는 로컬 환경이라 실제 autograd 테스트 1개는 건너뛰었습니다.
- 다음 명령은 PyTorch 없이 저장된 AP·보정 기록·뉴런 선택·모델 참조 해시의 일관성을 확인합니다.

```bash
python tools/verify_ofp_handoff.py
python -m unittest nuwa.experiments.tests.test_workflow nuwa.experiments.tests.test_numeric -v
```

실제 데이터·checkpoint 로딩, CUDA 연산, AP 재현은 이 업로드 준비 환경에서 검증하지 않았습니다. 원래 소스와 같다는 검증이 새로운 하드웨어에서의 재현 성공을 의미하지는 않습니다.
