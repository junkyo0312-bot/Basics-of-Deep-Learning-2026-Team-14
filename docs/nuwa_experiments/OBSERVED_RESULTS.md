# 분리 전 노트북에서 관찰한 결과

아래는 사용자가 T4에서 실행한 노트북 로그입니다. 이번 분리 버전을 새로 GPU 실행한 결과가 아닙니다. 말 train 187개체, validation 30개체, 공식 split 1, ViTPose Base입니다.

| 실험 | baseline AP | anchor AP | Activation AP | Taylor AP |
|---|---:|---:|---:|---:|
| 40% MAC 압축, 전체 train ranking, FC2 보정 | 85.06 | 85.06 | 79.36 | 83.30 |
| 20% MAC 압축, FC2 보정 | 85.06 | 85.06 | 83.41 | 85.43 |
| 선택한 20% 모델의 test, 59개체 | 77.88 | 78.29 | 76.66 | 78.32 |

Taylor는 같은 압축 구조에서 Activation보다 validation +3.94 AP(40%), +2.02 AP(20%), test +1.66 AP(20%)를 보였습니다. test에서 anchor와의 +0.03 AP 차이는 우월성을 주장할 근거로 보기 어렵습니다. 반복 seed 결과는 아직 확보되지 않았습니다.

40% 진단의 보정 전 AP는 Activation 3.60, Taylor 24.35였습니다. FC2 보정 후 각각 79.36, 83.30으로 회복했습니다. 보정이 손실을 크게 줄였지만 추가 압축 전체가 원본/anchor보다 좋아진다는 보장은 없습니다.

40% 모델 두 방법 모두 약 52.51M/11.105 GMAC, 20%는 약 71.40M/14.818 GMAC입니다. 같은 구조의 단일 latency 차이를 알고리즘 속도 개선으로 해석하지 않습니다.

현재 anchor는 SKP 10,000 update를 실행했어도 validation 최적 step이 **0**으로 선택된 파일입니다. 팀원이 보고한 anchor AP 87.02를 재현했다고 주장할 수 없습니다. 팀원 가중치/설정을 받으면 별도 reference로 같은 비교를 반복해야 합니다.

출처 폴더: `horse_fc2_diagnostic_20261124_171214_037992`, `horse_taylor_rate02_20261124_173933_648122`; 모두 사용자 Drive의 outputs 아래입니다.
