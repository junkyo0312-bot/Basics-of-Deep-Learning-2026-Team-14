# 원하는 방법 하나만 실행하기

아래 명령은 **기존 SKP anchor에서 모델 하나만 새로 압축**합니다. 과거 `outputs/...` 실험 폴더나 미리 실행한 Activation/Taylor 대조군은 필요하지 않습니다. SKP 재학습은 하지 않습니다.

| 원하는 실행 | 명령의 method | 뉴런 중요도 | FC2 보정 | 필요한 PR |
|---|---|---|---|---|
| Taylor만 | `taylor` | Pose Loss Taylor | 기존 global | #1 |
| 순차 보정만 | `sequential` | 기존 Activation | 현재 prefix에서 순차 | #1 + #2 |
| 둘 다 | `combined` | Pose Loss Taylor | 현재 prefix에서 순차 | #1 + #2; 전용 launcher/예제는 #3 |

세 PR 병합 순서는 #1 → #2 → #3입니다. 아직 병합 전인 Fork에서 실행하려면 사용할 PR들의 변경을 로컬 작업 브랜치에 합쳐야 합니다. 각 원격 브랜치에 다른 PR의 파일이 자동으로 들어 있는 것은 아닙니다.

## 1. 입력과 환경 준비

루트 `SETUP.md` 또는 `tools/setup_nuwa_colab.py`의 환경을 준비합니다. 실제 실행에는 PyTorch·MMCV·묶음 MMPose, 데이터 및 가중치가 필요합니다. Colab은 GPU 런타임에서 `/content/nuwa-env/bin/python`을 사용합니다. 명령은 프로젝트 root에서 실행하세요.

- AP-10K: `data/ap-10k/data` 이미지 및 `data/ap-10k/annotations` annotation
- baseline: `checkpoints/split_base/ap10k.pth` (AP-10K용 split 가중치)
- anchor: 해당 종·split의 SKP `anchor.pth`와 metadata
- config: `vitpose/configs/animal/2d_kpt_sview_rgb_img/topdown_heatmap/ap10k/ViTPose_base_ap10k_256x192.py`

`--reference`는 `anchor_reference.json`, anchor 폴더 또는 `anchor.pth`를 받습니다. baseline·config·종·split을 reference/anchor metadata에서 확인하고 해시가 다르면 중단합니다. 단독 `.pth`의 metadata를 읽을 때도 PyTorch가 필요할 수 있습니다. 다른 종은 그 종의 reference를 지정하세요. `--settings`는 선택 사항이며 anchor의 종·split과 연결된 baseline/config가 우선합니다.

아래 예시는 `checkpoints/team_horse_base_8702/anchor.pth`에 말 anchor를 둔 경우입니다. 실제 받은 위치로 바꾸세요. [원본 Drive](https://drive.google.com/drive/folders/1KID88vA3XSabqar6U4WY2kdZGhI8MpNy)의 자료는 별도로 접근 권한이 필요하며 Git에는 모델·데이터를 포함하지 않습니다.

## 2. 원하는 명령 하나 선택

Taylor만:

```bash
python -m nuwa.experiments.run_single --method taylor --reference checkpoints/team_horse_base_8702/anchor.pth --pruning-rate 0.4 --device cuda:0 --out-dir outputs/horse_taylor_only
```

순차 보정만:

```bash
python -m nuwa.experiments.run_single --method sequential --reference checkpoints/team_horse_base_8702/anchor.pth --pruning-rate 0.4 --device cuda:0 --out-dir outputs/horse_sequential_only
```

Taylor + 순차 보정:

```bash
python -m nuwa.experiments.run_single --method combined --reference checkpoints/team_horse_base_8702/anchor.pth --pruning-rate 0.4 --device cuda:0 --out-dir outputs/horse_combined
```

동일 기능의 전용 명령은 각각 `python -m nuwa.experiments.run_taylor`, `run_sequential`, `run_combined`입니다. 전용 명령에서는 `--method`를 생략하며 나머지 인자는 같습니다. 예를 들어:

```bash
python -m nuwa.experiments.run_taylor --reference checkpoints/team_horse_base_8702/anchor.pth --out-dir outputs/taylor_new --device cuda:0 --evaluate
```

## 3. 실행 옵션

| 옵션 | 기본값/동작 |
|---|---|
| `--pruning-rate 0.4` | 원본 전체 모델 matrix MACs의 목표 감소 비율. 달성값은 보고서 확인 |
| `--seed 42` | 기본 42. dataset 생성 전부터 crop RNG 고정 |
| `--calibration-samples 128` | FC2 보정용 train crop 수. 기본 128 |
| `--importance-samples N` | 중요도 계산용 train crop 수. 생략 시 설정 JSON 또는 전체 train |
| `--settings FILE.json` | 선택적 OFP 설정. CLI에서 명시한 값이 우선 |
| `--evaluate` | 선택 모델 + baseline + anchor만 validation 평가. 생략하면 모델만 생성 |
| `--dry-run` | 입력 reference 확인 후 계획만 출력. 모델 연산·crop 수집·출력 폴더 생성 없음 |
| `--device auto/cpu/cuda:0` | 기본 auto. CPU 실행도 가능하지만 전체 모델에서는 시간이 오래 걸림 |
| `--out-dir DIR` | 필수. 덮어쓰지 않으므로 매번 새 폴더 지정 |

`--dry-run`에도 reference, baseline, config 파일은 필요합니다. 실제 GPU 동작을 검증하는 smoke test가 아닙니다. 출력되는 `main.py prune` 계획은 설명용입니다. **해당 내부 명령을 복사해서 실행하면 Taylor/순차 adapter가 빠지므로 반드시 위 `run_single` 또는 전용 명령을 사용하세요.**

## 4. 출력과 알고리즘 범위

예를 들어 `--method combined --out-dir outputs/horse_combined`이면:

- `outputs/horse_combined/combined/edge.pth`: 최종 모델
- `outputs/horse_combined/combined/ofp_report.json`: 구조·뉴런 선택·보정 결과와 method
- `outputs/horse_combined/experiment_settings.json`: 입력 조건·코드 해시
- `outputs/horse_combined/fixed_crops_metadata.json`: train 입력·crop 해시
- `outputs/horse_combined/experiment_result.json`: 완료 상태와 모델 위치
- `outputs/horse_combined/comparison/comparison.md`: `--evaluate`를 지정했을 때만 생성

`taylor`, `sequential`은 모델 하위 폴더명도 각각 같습니다. 출력 폴더 최상위의 `edge.pth`가 아닙니다. 실패 시 `state.json`에 실패를 기록하며 완료 결과로 표시하지 않습니다.

Taylor는 가중치를 학습시키지 않고 이미지별 `abs(dL/dgate)`로 중요도를 구합니다. 순차 방식은 모든 층의 선택 뉴런을 post-MHA 모델 점수로 먼저 고정한 뒤, 앞선 층을 압축한 현재 모델에서 다음 FC2 입력 특징을 다시 수집합니다. MHA 압축·층별 폭 배분·최소제곱 계산은 원래 OFP를 사용합니다. 별도의 teacher나 과거 비교 모델은 사용하지 않습니다.

기존 수집 adapter 호환을 위해 초기 global 특징도 수집하지만, 순차 모드의 FC2 복원에는 그 파일을 사용하지 않고 층별 특징을 다시 수집합니다. 따라서 순차 실행에는 추가 수집 비용이 있습니다. 각 방법은 모델 하나만 만들며 다른 방법의 모델을 내부 대조군으로 생성하지 않습니다.

adapter는 실행 중 함수 연결을 잠시 교체한 뒤 예외가 발생해도 복원합니다. 같은 Python 프로세스의 여러 스레드에서 동시에 실행하지 마세요. 병렬 실행이 필요하면 별도 프로세스와 출력 폴더를 사용하세요.

이번 명령은 새로운 실행 경로입니다. 보존된 2026-11-25 AP를 자동 재현했다고 간주하지 마세요. 동일 조건·버전에서 `--evaluate`로 확인해야 합니다. 이전 실행을 그대로 재구성하는 `horse_four_way.py`/`dog_four_way.py`와 기록은 별도로 유지했습니다.
