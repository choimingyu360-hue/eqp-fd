"""다변량 모델: 시즈닝 보정 + PCA + Hotelling T² / SPE(Q) + 기여도.

왜 다변량인가
  밸브 개도와 포어라인 압력은 같은 원인(펌프 상태)으로 함께 움직인다. 진공 누설이 생기면
  밸브만 더 열리고 포어라인은 그대로라서, 각각은 정상 범위 안인데 '둘의 관계'가 깨진다.
  단변량 관리도는 이런 관계 이상을 볼 수 없다.

- T²  : 정상 데이터가 퍼진 방향(주성분 공간) 안에서 중심에서 얼마나 멀리 갔나 (기존 관계 안의 큰 변화)
- SPE : 주성분으로 설명되지 않는 잔차의 크기 (관계 자체가 깨진 변화)

시즈닝 보정
  PM 후 챔버 벽에 폴리머가 쌓이면서 DC 바이어스 등이 서서히 변한다. 이 정상 드리프트를 그대로
  학습하면 관리한계가 넓어져 둔해지고, PM 직후 데이터만 학습하면 PM 주기 후반에 오경보가 쏟아진다.
  그래서 특징마다 '시즈닝 진행도'에 대한 회귀식을 학습 데이터로 맞추고, 그 예측값을 빼고 남은
  잔차로 PCA를 학습한다.
"""
from __future__ import annotations

import io
import json

import numpy as np
from scipy import stats

from .features import FEATURES, SENSOR_OF
from .sim import seasoning


class PCAModel:
    def __init__(self, var_target: float = 0.99, max_pc: int = 26, compensate: bool = True):
        self.var_target, self.max_pc, self.compensate = var_target, max_pc, compensate

    # ---------------------------------------------------------------- 학습
    def fit(self, X: np.ndarray, since_pm: np.ndarray) -> "PCAModel":
        n, p = X.shape
        if n < 3 * self.max_pc:
            raise ValueError(f"학습 웨이퍼가 너무 적음: {n}장 (최소 {3 * self.max_pc}장)")
        s = seasoning(np.asarray(since_pm))
        if self.compensate:
            A = np.column_stack([np.ones(n), s])
            self.coef = np.linalg.lstsq(A, X, rcond=None)[0]            # (2, p): 절편, 기울기
        else:
            self.coef = np.vstack([X.mean(axis=0), np.zeros(p)])
        R = X - self._trend(s)
        self.sd = R.std(axis=0, ddof=1)
        self.sd[self.sd < 1e-9] = 1.0                                    # 변동 없는 특징은 그대로 둠
        Z = R / self.sd
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = S ** 2 / (n - 1)
        cum = np.cumsum(lam) / lam.sum()
        k = int(min(self.max_pc, np.searchsorted(cum, self.var_target) + 1))
        self.k, self.n, self.p = k, n, p
        self.P = Vt[:k].T                                                # (p, k) 적재 행렬
        self.lam = lam[:k]
        self.explained = float(cum[k - 1])
        resid = lam[k:]
        self.lim = {}
        for a in (0.99, 0.999):
            # Hotelling T²: 새 관측치용 F 분포 한계
            f = stats.f.ppf(a, k, n - k)
            t2 = k * (n - 1) * (n + 1) / (n * (n - k)) * f
            # SPE: Jackson–Mudholkar 근사 (잔차 고유값 θ1, θ2, θ3)
            th1, th2, th3 = resid.sum(), (resid ** 2).sum(), (resid ** 3).sum()
            h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
            c = stats.norm.ppf(a)
            spe = th1 * (c * np.sqrt(2 * th2 * h0 ** 2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0)
            self.lim[a] = {"t2": float(t2), "spe": float(spe)}
        return self

    def _trend(self, s: np.ndarray) -> np.ndarray:
        s = np.atleast_1d(s)
        return self.coef[0] + np.outer(s, self.coef[1])

    # ---------------------------------------------------------------- 점수
    def score(self, X: np.ndarray, since_pm) -> dict:
        X = np.atleast_2d(X)
        Z = (X - self._trend(seasoning(np.asarray(since_pm)))) / self.sd
        T = Z @ self.P                                    # 주성분 점수
        E = Z - T @ self.P.T                              # 잔차
        t2 = (T ** 2 / self.lam).sum(axis=1)
        spe = (E ** 2).sum(axis=1)
        # 기여도: T²는 Westerhuis 방식(변수별 몫, 음수 가능), SPE는 잔차 제곱
        c_t2 = Z * ((T / self.lam) @ self.P.T)
        c_spe = E ** 2
        return {"t2": t2, "spe": spe, "c_t2": c_t2, "c_spe": c_spe, "z": Z}

    def alarm_level(self, t2: np.ndarray, spe: np.ndarray) -> np.ndarray:
        """0 정상, 1 경고(99% 한계 초과), 2 심각(99.9% 한계 초과)."""
        l99, l999 = self.lim[0.99], self.lim[0.999]
        lvl = ((t2 > l99["t2"]) | (spe > l99["spe"])).astype(int)
        lvl[(t2 > l999["t2"]) | (spe > l999["spe"])] = 2
        return lvl

    @staticmethod
    def sensor_contrib(c_t2_row: np.ndarray, c_spe_row: np.ndarray, t2_ratio: float, spe_ratio: float) -> dict:
        """특징 기여도를 센서별로 합친다. 한계를 더 많이 넘은 통계량 쪽 기여도에 가중치를 준다."""
        w_t2 = max(t2_ratio, 0.0)
        w_spe = max(spe_ratio, 0.0)
        ct = np.abs(c_t2_row) / (np.abs(c_t2_row).sum() or 1)
        cs = c_spe_row / (c_spe_row.sum() or 1)
        mix = (w_t2 * ct + w_spe * cs) / ((w_t2 + w_spe) or 1)
        out: dict[str, float] = {}
        for sensor, v in zip(SENSOR_OF, mix):
            out[sensor] = out.get(sensor, 0.0) + float(v)
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def top_features(self, c_t2_row, c_spe_row, n: int = 5) -> list[tuple[str, float]]:
        mix = np.abs(c_t2_row) / (np.abs(c_t2_row).sum() or 1) + c_spe_row / (c_spe_row.sum() or 1)
        idx = np.argsort(-mix)[:n]
        return [(FEATURES[i], float(mix[i] / 2)) for i in idx]

    # ---------------------------------------------------------------- 저장
    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, coef=self.coef, sd=self.sd, P=self.P, lam=self.lam,
                            meta=np.frombuffer(json.dumps({
                                "k": self.k, "n": self.n, "p": self.p, "explained": self.explained,
                                "compensate": self.compensate, "var_target": self.var_target,
                                "lim": {str(k): v for k, v in self.lim.items()}}).encode(), dtype=np.uint8))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, b: bytes) -> "PCAModel":
        d = np.load(io.BytesIO(b))
        meta = json.loads(d["meta"].tobytes().decode())
        m = cls(var_target=meta["var_target"], compensate=meta["compensate"])
        m.coef, m.sd, m.P, m.lam = d["coef"], d["sd"], d["P"], d["lam"]
        m.k, m.n, m.p, m.explained = meta["k"], meta["n"], meta["p"], meta["explained"]
        m.lim = {float(k): v for k, v in meta["lim"].items()}
        return m
