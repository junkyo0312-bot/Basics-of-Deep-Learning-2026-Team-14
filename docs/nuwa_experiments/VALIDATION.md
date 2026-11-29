# 분리 버전 검증 기록

- 원본 ZIP의 파일 1,576개 모두 바이트 단위로 동일합니다. 추가 파일만 제공합니다.
- 노트북에서 추출한 핵심 함수 7개가 원래 함수와 AST 단위로 동일합니다: Taylor 점수, crop 수집, 활성값/보정 수집, OFP collector, main 어댑터, 동일 조건 검사, 수치 검증.
- `python -m unittest discover -s nuwa/experiments/tests -t . -v`: 총 15개 중 14개 통과, Torch가 없는 로컬 환경에서 수치 테스트 1개 skip.
- 통과 항목은 재현/reference/개량/test 연결, 설정 전달, anchor 변경 감지, 비교 조건 불일치 감지, 결과 덮어쓰기 차단, collector 복원, test 이미지 겹침 검사 등입니다. 가짜 backend를 쓰는 연결 검사는 AP/압축 계산의 검증을 대체하지 않습니다.
- 두 노트북의 모든 Python 셀은 문법 검사에 통과했고 실행 출력은 비웠습니다. Python 모듈의 3.9 문법도 검사했습니다.
- 분리 전 첨부 노트북에서는 T4 실험과 수치 검사가 성공했습니다. 이번 분리 코드 자체의 새 T4 전체 실행은 수행하지 못했습니다.

실제 사용 환경에서 먼저 아래를 실행하세요.

```bash
python -m nuwa.experiments.checks
python -m unittest discover -s nuwa/experiments/tests -t . -v
```

그다음 기존 완료 결과를 등록하고, 별도로 복사한 설정 JSON에서 `importance_samples`를 32로 줄여 개량 경로를 먼저 확인할 수 있습니다. 정식 비교는 원래 설정과 새 출력 폴더를 사용합니다. 기존 실험과 결과가 다르면 source hash, anchor 선택 step, crop hash, 보정 샘플 수부터 확인하세요.
