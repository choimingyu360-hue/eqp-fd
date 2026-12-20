"""트레이스 → 특징(웨이퍼 1장 = 숫자 벡터 1개).

FDC에서 원시 트레이스를 그대로 비교하지 않는 이유
- 웨이퍼마다 단계 길이가 달라 샘플 수가 다르다(종말점 검출).
- 단계마다 설정값이 달라서, 단계를 섞어 평균을 내면 의미가 없다.
그래서 '레시피 단계별 × 센서별 요약값'을 특징으로 쓴다.

특징 29개
- 단계 3 × 센서 8의 평균 (24개). 단계 전환 직후 2초는 과도 응답이라 뺀다.
- 메인 식각 RF 순방향 전력의 최댓값과 표준편차 (2개): 순간 급증(아킹)은 평균에 거의 안 묻어난다.
- 단계 길이 (3개): 종말점 검출 지연.

처음에는 단계 × 센서마다 평균·표준편차·최댓값·기울기를 모두 넣은 99개를 썼다. 그런데 정보가 없는
잡음 특징이 대부분이라, PCA 잔차(SPE)가 잡음으로 채워져 진공 누설 같은 관계 이상이 묻혔다
(누설 검출률 20%). 물리적으로 의미 있는 29개로 줄이자 검출률이 크게 올랐다. → README 트러블슈팅
"""
from __future__ import annotations

import numpy as np

from .sim import SENSORS, STEPS

SKIP_TRANSIENT = 2
EXTRA = ["MAIN.RF_FWD.max", "MAIN.RF_FWD.std"]


def feature_names() -> list[str]:
    names = [f"{step}.{sensor}.mean" for step, _ in STEPS for sensor in SENSORS]
    names += EXTRA
    names += [f"{step}.STEP_TIME.dur" for step, _ in STEPS]
    return names


FEATURES = feature_names()
SENSOR_OF = np.array([n.split(".")[1] for n in FEATURES])       # 기여도를 센서별로 묶을 때 사용
RF = SENSORS.index("RF_FWD")


def extract(trace: np.ndarray, step_index: np.ndarray) -> np.ndarray:
    means, durs = [], []
    rf_max = rf_std = 0.0
    for k in range(len(STEPS)):
        idx = np.flatnonzero(step_index == k)
        durs.append(len(idx))
        seg = trace[idx[SKIP_TRANSIENT:]] if len(idx) > SKIP_TRANSIENT + 2 else trace[idx]
        means.append(seg.mean(axis=0))
        if STEPS[k][0] == "MAIN":
            rf_max, rf_std = seg[:, RF].max(), seg[:, RF].std()
    return np.concatenate(means + [np.array([rf_max, rf_std]), np.array(durs, dtype=float)])


def extract_many(wafers) -> np.ndarray:
    return np.vstack([extract(w.trace, w.step_index) for w in wafers])
