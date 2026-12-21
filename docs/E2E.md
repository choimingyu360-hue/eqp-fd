# FDC → MES 연동 검증 결과 (자동 생성)

`python scripts/e2e_with_mes.py`로 다시 만들 수 있다. 두 서비스를 별도 프로세스로 띄우고, 사이에 장애 프록시를 둔다.

## ① 이상 발견 → ② 생산 영향

| 항목 | 값 |
|---|---|
| LOT | **D00088** (MES에서 ETCH02 식각 중이던 LOT) |
| FDC 판정 | 웨이퍼 ETCH02-PM1-01176 · 심각(99.9% 초과) · SPE 한계의 3.5배 · 의심 센서 VALVE_POS, FORELINE |
| MES 이벤트 전 | RUNNING |
| MES 이벤트 직후 | RUNNING + FDC 인터락 #54 PM1 VALVE_POS,FORELINE |
| MES 트랙아웃 후 | HOLD (스텝 14 → 15) |
| MES 설비 | ETCH02: FDC 인터락 #54 PM1 VALVE_POS,FORELINE |

LOT 이력 (마지막 5건)

| 이벤트 | 스텝 | 내용 |
|---|---|---|
| ARRIVE | 14 | ETCH |
| TRACK_IN | 14 | ET-CONT |
| FUTURE_HOLD | 14 | FDC 인터락 #54 PM1 VALVE_POS,FORELINE |
| TRACK_OUT | 14 | ET-CONT |
| HOLD | 15 | FDC 인터락 #54 PM1 VALVE_POS,FORELINE |

## ③ 통신 장애와 복구

| 상황 | LOT | 장애 중 전송 성공 | 장애 중 미전송 | 복구 후 전송 | MES의 중복 판별 |
|---|---|---|---|---|---|
| 연결 끊김 | D00091 | 0건 | 1건 | 1건 | - |
| 응답 유실 (MES는 처리함) | D00104 | 0건 | 1건 | 1건 | 1건 |

## 대조 결과

| 항목 | 값 |
|---|---|
| FDC가 만든 이벤트 | 6건 (미전송 0건) |
| 전송 시도 / 실패 | 8회 / 2회 |
| MES가 받은 고유 이벤트 | 6건 |
| **누락** | **0건** |
| 같은 이벤트를 다시 받은 횟수 | 1건 → MES가 모두 '이미 처리함'으로 응답, 상태 변경 없음 |
| **LOT별 FDC 홀드 횟수** | D00088 1회, D00091 1회, D00104 1회 → 중복 홀드 **0건** |
