# 2. 순차 FC2 보정 단독

**과거 실험 없이 순차 보정 하나만 실행:** `python -m nuwa.experiments.run_sequential --reference checkpoints/team_horse_base_8702/anchor.pth --out-dir outputs/sequential_new --device cuda:0`.
최종 모델은 `outputs/sequential_new/sequential/edge.pth`입니다. Activation 점수와 순차 보정만 적용하며 Taylor·대조군·SKP 학습은 실행하지 않습니다. `--evaluate`를 추가하면 validation 평가도 합니다. 자세한 준비와 옵션은 [단일 방법 실행 안내](RUN_SINGLE.md)를 참고하세요. 아래 `sequential_activation` 명령은 과거 실험을 재구성할 때만 사용합니다.

뉴런 선택은 Activation으로 고정하고, 앞선 층을 압축한 현재 모델에서 다음 층의 보정 특징을 다시 수집합니다. FC2 최소제곱 계산법과 선택 뉴런은 유지합니다. 복원 목표는 현재 입력에 원래 local FC2를 적용한 출력이며, 별도 전체 teacher는 사용하지 않습니다.

**의존성: Taylor/공통 실험 도구 PR을 먼저 병합해야 합니다.** 이 PR의 실행 코드는 그 PR의 `nuwa.experiments.common`, `data`, `references`를 사용합니다. 이 PR 자체는 Taylor ranking을 적용하지 않습니다.

| Activation 선택 고정 | 기존 FC2 AP | 순차 FC2 AP |
|---|---:|---:|
| 말 | 83.72 | 84.75 |
| 개 | 65.30 | 65.93 |

말 선행 실험의 원문·설정·crop 메타데이터·실행 로그는 `results/horse_activation/`에 포함합니다. 개 수치는 후속 결합 비교 PR의 개 전체 실행 기록에서 얻었습니다. 위 표는 저장된 단일 split/anchor validation 결과로 GPU에서 재실행하지 않았습니다.

## 구현과 실행

`nuwa/experiments/sequential_activation.py`는 말 선행 실행에 보존된 `notebook_code.txt`의 계산 구현을 그대로 옮겼습니다. 마지막 자동 호출만 명시적인 CLI로 바꾸고 새 출력 폴더에 원문 snapshot을 보존합니다.

```bash
python -m nuwa.experiments.sequential_activation --from-run outputs/improvement/team_anchor8702_activation_vs_taylor_40pct_20261125_080706_084358 --out-dir outputs/horse_activation_new --device cuda:0
```

완료된 원본 global 실험의 모델·보고서·reference와 baseline·팀원 anchor·AP-10K가 필요합니다. 이 PR에 있는 소형 `results` 기록은 모델 폴더를 대신하지 않습니다. 새 crop에서 Activation global 대조군과 sequential 모델을 모두 다시 만듭니다.

입력은 [Drive 원본 global 실험](https://drive.google.com/drive/folders/1G1GfNbBy5k7S3F_cAa7qnmuP8TYIx8X9), 기존 결과는 [Drive Activation 순차 실험](https://drive.google.com/drive/folders/10n7jIzYxbV8duuF6Rlzeb8oCmSZ7h1MQ)에 있습니다. 원래 경로 구조를 복구하고 새 출력 디렉터리를 사용하세요.

이번 분리에서 GPU 실행은 하지 않았습니다. 통합 작업본의 AST 검사로 기존 계산 구현이 원문과 일치함을 확인했습니다. 실행 함수에 포함된 실제 Torch CPU 검사 세 개는 해당 ML 환경에서 실행됩니다.
