"""단변량 관리도: Shewhart, EWMA, CUSUM.

- Shewhart : 점 하나가 평균 ± 3σ를 벗어나면 신호. 큰 변화에 빠르고 작은 변화에 느리다.
- EWMA     : 과거 값을 지수 가중 평균(λ)해서 작은 평균 이동을 누적해 잡는다.
- CUSUM    : 기준값(μ ± kσ)을 넘는 양을 누적한다. h를 넘으면 신호.

세 관리도 모두 같은 인터페이스(start / update)를 쓴다. update는 벡터 단위로 동작해서
여러 특징을 동시에 감시할 때도, ARL 모의실험에서 수천 개 계열을 한꺼번에 돌릴 때도 같은 코드를 쓴다.
검증: ARL 모의실험 결과를 교과서 값(Montgomery, SQC)과 비교한다.
"""
from __future__ import annotations

import numpy as np


class Chart:
    name = "BASE"

    def start(self, n: int) -> dict:
        return {"t": np.zeros(n)}

    def update(self, s: dict, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def reset(self, s: dict, mask: np.ndarray) -> None:
        for v in s.values():
            v[mask] = 0

    def run(self, z: np.ndarray) -> np.ndarray:
        """z: (시간, 변수) 표준화 값. 변수 중 하나라도 신호면 그 시점은 신호.
        신호가 나면 원인을 조치했다고 보고 모든 변수의 누적 상태를 재설정한다."""
        T, p = z.shape
        s = self.start(p)
        out = np.zeros(T, bool)
        for i in range(T):
            sig = self.update(s, z[i])
            if sig.any():
                out[i] = True
                self.reset(s, np.ones(p, bool))
        return out


class Shewhart(Chart):
    name = "Shewhart"

    def __init__(self, L: float = 3.0):
        self.L = L

    def update(self, s, x):
        return np.abs(x) > self.L

    def run(self, z):                      # 상태가 없으니 한 번에 계산
        return (np.abs(z) > self.L).any(axis=1)


class EWMA(Chart):
    name = "EWMA"

    def __init__(self, lam: float = 0.2, L: float = 2.962, exact: bool = True):
        self.lam, self.L = lam, L           # λ=0.2, L=2.962 → ARL0 ≈ 500
        self.exact = exact                  # True: 초기 구간의 좁은 한계(시간 가변), False: 점근 한계

    def start(self, n):
        return {"t": np.zeros(n), "e": np.zeros(n)}

    def update(self, s, x):
        lam = self.lam
        s["t"] += 1
        s["e"] = lam * x + (1 - lam) * s["e"]
        grow = (1 - (1 - lam) ** (2 * s["t"])) if self.exact else 1.0
        width = self.L * np.sqrt(lam / (2 - lam) * grow)
        return np.abs(s["e"]) > width


class CUSUM(Chart):
    name = "CUSUM"

    def __init__(self, k: float = 0.5, h: float = 5.0):
        self.k, self.h = k, h               # k=0.5, h=5 → ARL0 ≈ 465, 1σ 이동 ARL ≈ 10.4

    def start(self, n):
        return {"t": np.zeros(n), "hi": np.zeros(n), "lo": np.zeros(n)}

    def update(self, s, x):
        s["hi"] = np.maximum(0, x - self.k + s["hi"])
        s["lo"] = np.maximum(0, -x - self.k + s["lo"])
        return (s["hi"] > self.h) | (s["lo"] > self.h)


def arl(chart: Chart, shift: float, runs: int = 4000, max_len: int = 20000, seed: int = 0) -> float:
    """평균 이동 shift(σ 단위)에서 첫 신호까지 걸린 점 수의 평균 (계열 runs개를 동시에 모의)."""
    rng = np.random.default_rng(seed)
    s = chart.start(runs)
    alive = np.ones(runs, bool)
    length = np.full(runs, float(max_len))
    for t in range(1, max_len + 1):
        sig = chart.update(s, rng.normal(shift, 1.0, runs)) & alive
        length[sig] = t
        alive &= ~sig
        if not alive.any():
            break
    return float(length.mean())


# 교과서 값 (Montgomery, Introduction to Statistical Quality Control; EWMA λ=0.2 L=2.962 점근 한계,
# CUSUM k=0.5 h=5). 시간 가변 한계를 쓰는 EWMA는 시작부터 이동이 있으면 교과서 값보다 빨리 잡는다.
TEXTBOOK_ARL = {
    "Shewhart": {0.0: 370.4, 0.5: 155.2, 1.0: 43.9, 1.5: 15.0, 2.0: 6.3},
    "EWMA": {0.0: 500.0, 0.5: 41.8, 1.0: 10.5, 1.5: 5.5, 2.0: 3.7},
    "CUSUM": {0.0: 465.0, 0.5: 38.0, 1.0: 10.4, 1.5: 5.75, 2.0: 4.01},
}
