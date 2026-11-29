# 재현과 Taylor OFP 개량 실험

원하는 방법 하나만 새로 실행하려면 [단일 방법 실행 안내](RUN_SINGLE.md)를 사용하세요. 이 문서의 `improve` 예시는 기존 Activation/Taylor 비교 흐름입니다.

기존 `main.py`와 `nuwa/method` 파일을 수정하지 않고 추가하는 실험 모듈입니다. 실험 구현은 `.py`, 조건은 JSON, 코랩은 설치와 실행만 담당합니다. 임시 Python 파일을 만드는 bootstrap은 없습니다.

## 구성

| 위치 | 역할 |
|---|---|
| `notebooks/01_reproduce.ipynb` | 기존 재현 또는 완료 결과 등록 |
| `notebooks/02_improve.ipynb` | 같은 anchor에서 개량 비교와 선택적 test 평가 |
| `nuwa/experiments/reproduce.py` | 원래 main.py 단계 실행, reference 저장 |
| `nuwa/experiments/references.py` | anchor·baseline·config 경로와 해시 검증 |
| `nuwa/experiments/improve.py` | Activation/Taylor 공통 조건 비교 |
| `nuwa/experiments/taylor.py` | Pose Loss에 대한 이미지별 gate gradient 점수 |
| `nuwa/experiments/data.py` | 고정 train crop, 활성값과 보정 특징 수집 |
| `nuwa/experiments/ofp.py` | 기존 OFP와 수집 함수를 연결하는 어댑터 |
| `nuwa/experiments/evaluate_test.py` | 선택된 모델의 독립 test 평가 |
| `configs/nuwa_experiments/` | 10,000-step 재현, 20%/40% 개량 조건 |
| `tools/setup_nuwa_colab.py` | 코랩 전용 Python 3.9 환경 설치 |

## 입력 배치

프로젝트 root에 `data/ap-10k/data`, `data/ap-10k/annotations`, `checkpoints/split_base/ap10k.pth`가 필요합니다. 마지막 파일은 원래 ViTPose++ 가중치를 split한 AP-10K 가중치입니다. 이 패키지는 데이터/가중치를 다운로드하거나 이동하지 않습니다. 다른 위치를 쓰려면 설정 JSON을 복사해 수정하세요.

## 서버에서 실행

원래 SETUP.md 환경이 준비되어 있다면 프로젝트 root에서 실행합니다. 코랩 설치는 필요 없습니다. 먼저 실제 명령을 확인할 수 있습니다.

```bash
python -m nuwa.experiments.reproduce --settings configs/nuwa_experiments/horse_reproduce.json --out-dir outputs/reproduction/horse_new --dry-run
```

이미 완료된 실험이 있다면 다음 등록만 합니다. 모델을 다시 학습하거나 복사하지 않습니다.

```bash
python -m nuwa.experiments.reproduce --from-run outputs/horse_base_reproduction_20261125_003953 --out-dir outputs/reproduction/horse_import
```

처음부터 원래 NuWa를 재현할 때만 아래 명령을 실행합니다.

```bash
python -m nuwa.experiments.reproduce --settings configs/nuwa_experiments/horse_reproduce.json --out-dir outputs/reproduction/horse_new
```

재현 결과를 가져와 개량합니다. `anchor_reference.json` 대신 기존 재현 폴더 또는 메타데이터가 있는 anchor.pth도 지정할 수 있습니다.

```bash
python -m nuwa.experiments.improve --reference outputs/reproduction/horse_import/anchor_reference.json --settings configs/nuwa_experiments/horse_taylor_20.json --out-dir outputs/improvement/horse20
```

40%는 `horse_taylor_40.json`을 사용합니다. `--diagnostic`을 추가하면 Activation/Taylor 각각 FC2 보정 전·후를 비교합니다. 기본 비교는 두 모델 모두 보정합니다. seed 검증은 `--seed 43`처럼 별도 출력 폴더로 명시적으로 실행합니다. 자동 반복은 없습니다.

validation으로 조건을 선택한 뒤에만 test를 평가합니다.

```bash
python -m nuwa.experiments.evaluate_test --run-dir outputs/improvement/horse20 --out-dir outputs/test/horse20
```

`--prepare-only`는 test subset과 이미지 겹침 검사만 실행합니다. `--dry-run`은 실제 평가를 하지 않습니다.

## 코랩에서 실행

01/02 노트북을 Drive에 저장하고 `PROJECT`를 지정하세요. 새 런타임에서는 `INSTALL_ENV=True`로 두 설치 셀을 실행합니다. 설치 완료 환경을 재사용할 때는 False입니다. `RUN_JOB`과 `RUN_TEST`는 기본 False이며 실행할 셀만 True로 바꿉니다. 기존 결과 등록만 할 때는 GPU와 전용 환경 설치가 필요 없습니다.

프로젝트 경로를 유지한 채 서버로 옮기면 JSON의 상대 경로를 그대로 사용할 수 있습니다. reference는 모델 복사본이 아닙니다. 데이터·원본 가중치·anchor도 해당 상대 위치에 따로 전달해야 합니다. 외부 절대 경로를 사용했다면 새 경로로 등록을 다시 하세요. 팀원 anchor는 연결된 baseline/config도 함께 받아야 합니다.

## 비교 조건과 보존 범위

- 모델 eval, 가중치 고정, batch 1에서 이미지별 `abs(dL/dgate)`를 평균합니다. 토큰별 절댓값을 먼저 합하지 않습니다. AP 자체를 미분하지 않습니다.
- 동일 anchor, MHA 모델 해시, MLP 폭, 입력 crop 해시, 보정 특징을 확인합니다. train pipeline 결과를 한 번 고정해 두 방법에 재사용합니다.
- 기존 MHA 압축, 뉴런 수 배분, FC1 슬라이싱, FC2 최소제곱 보정을 호출합니다. 순차적 보정은 추가하지 않습니다.
- 원래 OFP는 소스 수정 없이 함수 수집 부분만 실행 중 잠시 교체하고 finally로 복원합니다. 독립 프로세스 실행을 전제로 하며 한 프로세스의 여러 스레드에서 동시 실행하지 마세요.
- 기존 재현 OFP는 원래 수집 경로 그대로입니다. 개량 비교에서는 고정 crop을 공유하므로 과거 OFP 결과와 완전히 같은 수치라고 가정하지 않습니다.
- 보정 특징은 실행 중 임시 디스크 파일로 공유하고 종료 시 정리합니다. 최종 모델에는 gate가 남지 않습니다.
- 출력은 새 폴더에만 저장합니다. 중단/실패 시 state와 로그, 이미 저장된 모델은 남습니다. optimizer resume 기능은 추가하지 않았습니다. 전체 재실행은 새 폴더를 사용하세요.
- 중요도 점수/보정 특징 캐시를 공유하므로 각 명령 시간만으로 두 방법의 독립 총비용을 비교하면 안 됩니다.

결과 폴더에는 설정, 입력 reference, 코드 해시, crop 메타데이터, OFP report, matched_conditions.json, comparison과 로그를 남깁니다. anchor는 원래 `anchor/anchor.pth`, 개량 모델은 `activation/edge.pth`와 `taylor/edge.pth`입니다. 진단 모드는 act_slice/act_comp/taylor_slice/taylor_comp를 사용합니다.

## GitHub 협업

기존 팀 브랜치와 구분한 새 브랜치에서 추가 파일만 검토해 커밋하세요. 데이터를 포함한 전체 폴더를 올리지 마세요. 패키지는 기존 파일을 수정하지 않습니다.

```bash
git switch -c experiment/pose-taylor-ofp
git add nuwa/experiments configs/nuwa_experiments notebooks/01_reproduce.ipynb notebooks/02_improve.ipynb tools/setup_nuwa_colab.py docs/nuwa_experiments
git diff --cached --stat
```

.ipynb 출력은 비워져 있습니다. 가중치(.pth), 데이터, outputs, 개인 인증 정보는 커밋 대상에서 제외하세요. 실험용 코드는 전용 디렉토리에 두어 팀원의 기존 main.py 명령에 영향을 주지 않습니다. 현재 패키지에는 commit/push 작업이 포함되지 않습니다.
