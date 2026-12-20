"""탐지 성능 평가: 방법별 오경보율, 이상 구간 탐지율, 탐지 지연, 원인 진단 정확도.

평가 데이터 (sim.generate)
- 챔버 4개 × 1,800장. 앞 600장(PM 2주기)은 정상 → 학습용.
- 뒤 1,200장에 이상 6종을 챔버마다 한 번씩, 40장씩 넣었다 → 이상 구간 24개, 이상 웨이퍼 960장.

지표
- 오경보율(FAR)   : 정상 웨이퍼 중 알람이 난 비율
- 구간 탐지율       : 이상 구간 24개 중 구간 안에서 한 번이라도 알람이 난 비율
- 탐지 지연         : 이상 시작부터 첫 알람까지 웨이퍼 수(중앙값)
- 웨이퍼 재현율     : 이상 웨이퍼 중 알람이 난 비율 (아킹은 35% 웨이퍼에만 실제 증상이 있다)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FEATURES, extract_many
from .model import PCAModel
from .sim import CHAMBERS, FAULTS, Wafer
from .spc import CUSUM, EWMA, Shewhart

# 엔지니어가 흔히 직접 고르는 감시 항목: 메인 식각 단계 센서 평균 8개 + RF 최댓값 + 메인 단계 길이
KEY_FEATURES = [f"MAIN.{s}.mean" for s in
                ["PRESSURE", "VALVE_POS", "FORELINE", "RF_FWD", "RF_REFL", "DC_BIAS", "CF4_FLOW", "ESC_TEMP"]]
KEY_FEATURES += ["MAIN.RF_FWD.max", "MAIN.STEP_TIME.dur"]
KEY_IDX = [FEATURES.index(f) for f in KEY_FEATURES]


@dataclass
class ChamberData:
    name: str
    wafers: list[Wafer]
    X: np.ndarray
    since_pm: np.ndarray
    fault: np.ndarray          # '' = 정상
    age: np.ndarray


def split_by_chamber(wafers: list[Wafer], X: np.ndarray | None = None) -> list[ChamberData]:
    X = extract_many(wafers) if X is None else X
    out = []
    for ch in CHAMBERS:
        idx = [i for i, w in enumerate(wafers) if (w.tool, w.chamber) == (ch.tool, ch.chamber)]
        ws = [wafers[i] for i in idx]
        out.append(ChamberData(f"{ch.tool}/{ch.chamber}", ws, X[idx],
                               np.array([w.since_pm for w in ws]),
                               np.array([w.fault or "" for w in ws]),
                               np.array([w.fault_age for w in ws])))
    return out


def univariate_z(cd: ChamberData, n_train: int, compensate: bool) -> np.ndarray:
    m = PCAModel(compensate=compensate).fit(cd.X[:n_train], cd.since_pm[:n_train])
    sc = m.score(cd.X[n_train:], cd.since_pm[n_train:])
    return sc["z"][:, KEY_IDX]


METHODS = ["Shewhart", "EWMA", "CUSUM", "EWMA+보정", "PCA", "PCA+보정", "하이브리드"]


def run_levels(method: str, cd: ChamberData, n_train: int = 600) -> np.ndarray:
    """학습 이후 구간의 웨이퍼별 알람 등급: 0 정상, 1 경고, 2 심각(99.9% 한계 초과)."""
    if method in ("PCA", "PCA+보정"):
        m = PCAModel(compensate=method == "PCA+보정").fit(cd.X[:n_train], cd.since_pm[:n_train])
        sc = m.score(cd.X[n_train:], cd.since_pm[n_train:])
        return m.alarm_level(sc["t2"], sc["spe"])
    if method == "하이브리드":           # PCA+보정 또는 (보정된 핵심 특징) EWMA
        ew = EWMA().run(univariate_z(cd, n_train, True)).astype(int)
        return np.maximum(run_levels("PCA+보정", cd, n_train), ew)
    chart = {"Shewhart": Shewhart(), "EWMA": EWMA(), "CUSUM": CUSUM(), "EWMA+보정": EWMA()}[method]
    return chart.run(univariate_z(cd, n_train, compensate=method.endswith("보정"))).astype(int)


def run_method(method: str, cd: ChamberData, n_train: int = 600) -> np.ndarray:
    return run_levels(method, cd, n_train) > 0


def interlock(levels: np.ndarray, refractory: int = 3) -> np.ndarray:
    """인터락 규칙: 99.9% 초과 1장, 또는 최근 3장 중 2장 이상 경고. 발동 직후 3장은 중복으로 세지 않는다."""
    out = np.zeros(len(levels), bool)
    last = -10 ** 9
    for i in range(len(levels)):
        window = levels[max(0, i - 2):i + 1]
        if (levels[i] == 2 or (levels[i] >= 1 and (window >= 1).sum() >= 2)) and i - last > refractory:
            out[i] = True
            last = i
    return out


def score_interlock(chambers: list[ChamberData], levels: list[np.ndarray], n_train: int = 600) -> dict:
    false_events, normal_n = 0, 0
    delays = {f: [] for f in FAULTS}
    caught = 0
    for cd, lv in zip(chambers, levels):
        ev = interlock(lv)
        f, age = cd.fault[n_train:], cd.age[n_train:]
        normal_n += int((f == "").sum())
        false_events += int((ev & (f == "")).sum())
        for name in FAULTS:
            hit = np.flatnonzero(ev & (f == name))
            if len(hit):
                caught += 1
                delays[name].append(int(age[hit[0]]) + 1)
    return {"false_per_1000": 1000 * false_events / normal_n, "caught": caught,
            "episodes": len(chambers) * len(FAULTS),
            "delay": {k: (float(np.median(v)) if v else None) for k, v in delays.items()},
            "caught_by_fault": {k: len(v) for k, v in delays.items()}}


def score_alarms(chambers: list[ChamberData], alarms: list[np.ndarray], n_train: int = 600) -> dict:
    normal_hits, normal_n = 0, 0
    episodes = []
    per_fault = {f: [0, 0] for f in FAULTS}
    for cd, a in zip(chambers, alarms):
        f, age = cd.fault[n_train:], cd.age[n_train:]
        normal_hits += int(a[f == ""].sum())
        normal_n += int((f == "").sum())
        for name in FAULTS:
            sel = f == name
            per_fault[name][0] += int(a[sel].sum())
            per_fault[name][1] += int(sel.sum())
            hit = np.flatnonzero(a & sel)
            episodes.append({"chamber": cd.name, "fault": name,
                             "delay": int(age[hit[0]]) + 1 if len(hit) else None})
    det = [e for e in episodes if e["delay"] is not None]
    return {
        "far": normal_hits / normal_n,
        "episode_rate": len(det) / len(episodes),
        "delay_median": float(np.median([e["delay"] for e in det])) if det else None,
        "recall": {k: v[0] / v[1] for k, v in per_fault.items()},
        "episode_by_fault": {k: sum(1 for e in episodes if e["fault"] == k and e["delay"] is not None)
                             for k in FAULTS},
        "delay_by_fault": {k: (float(np.median(d)) if (d := [e["delay"] for e in episodes
                                                             if e["fault"] == k and e["delay"] is not None]) else None)
                           for k in FAULTS},
        "episodes": episodes,
    }


def diagnosis(chambers: list[ChamberData], n_train: int = 600) -> dict:
    """PCA+보정 모델이 알람을 낸 이상 웨이퍼에서, 기여도 1·2위 센서가 진짜 원인과 맞는 비율."""
    res = {f: {"n": 0, "top1": 0, "top2": 0} for f in FAULTS}
    for cd in chambers:
        m = PCAModel(compensate=True).fit(cd.X[:n_train], cd.since_pm[:n_train])
        sc = m.score(cd.X[n_train:], cd.since_pm[n_train:])
        lvl = m.alarm_level(sc["t2"], sc["spe"])
        l99 = m.lim[0.99]
        for i in np.flatnonzero(lvl > 0):
            name = cd.fault[n_train + i]
            if not name:
                continue
            truth = FAULTS[name][0]
            rank = list(m.sensor_contrib(sc["c_t2"][i], sc["c_spe"][i],
                                         sc["t2"][i] / l99["t2"], sc["spe"][i] / l99["spe"]))
            res[name]["n"] += 1
            res[name]["top1"] += rank[0] == truth
            res[name]["top2"] += truth in rank[:2]
    return res
