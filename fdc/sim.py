"""식각 챔버 트레이스 생성기.

웨이퍼 1장 = 레시피 3단계(안정화 10초, 메인 식각 40초, 과식각 15초)를 1초 간격으로 기록한
센서 8개의 시계열이다. 정상 데이터에는 세 가지 변동을 넣었다.

1. 웨이퍼 간 변동: 펌프 컨덕턴스(u), RF 정합 상태(m), 웨이퍼 온도(w) 같은 숨은 요인이
   여러 센서를 동시에 움직인다. 그래서 센서끼리 상관관계가 생긴다(예: 밸브 개도 ↔ 포어라인 압력).
2. 시즈닝 드리프트: PM 직후부터 챔버 벽에 폴리머가 쌓이면서 DC 바이어스, 반사 전력, 정전척 온도가
   서서히 변한다. PM을 하면 처음으로 돌아간다.
3. 챔버 차이: 같은 모델이라도 챔버마다 기준값이 조금씩 다르다.

이상(fault) 6종은 실제 식각 설비에서 흔한 유형을 흉내 냈다. 각 이상에는 '진짜 원인 센서'를
라벨로 붙여 두고, 진단(기여도) 정확도를 채점할 때 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SENSORS = ["PRESSURE", "VALVE_POS", "FORELINE", "RF_FWD", "RF_REFL", "DC_BIAS", "CF4_FLOW", "ESC_TEMP"]
UNITS = {"PRESSURE": "mTorr", "VALVE_POS": "%", "FORELINE": "mTorr", "RF_FWD": "W", "RF_REFL": "W",
         "DC_BIAS": "V", "CF4_FLOW": "sccm", "ESC_TEMP": "°C"}
STEPS = [("STAB", 10), ("MAIN", 40), ("OVER", 15)]
# 단계별 설정값: 압력, RF 순방향 전력, CF4 유량
SETPOINT = {"STAB": (40.0, 0.0, 50.0), "MAIN": (40.0, 500.0, 50.0), "OVER": (25.0, 300.0, 30.0)}
PM_EVERY = 300

FAULTS = {
    # 이름: (진짜 원인, 설명)
    "LEAK": ("VALVE_POS", "진공 누설: 압력은 제어기가 맞추지만 밸브를 더 열어 보상하고, 포어라인과의 관계가 깨짐"),
    "RF_MATCH": ("RF_REFL", "RF 정합 불량이 점점 심해짐: 반사 전력이 40장에 걸쳐 서서히 증가"),
    "MFC_DRIFT": ("CF4_FLOW", "질량유량계 드리프트: CF4 유량이 설정보다 2% 적게 흐름"),
    "TEMP_BIAS": ("ESC_TEMP", "정전척 온도 센서 편차: +1.2°C 계단 변화"),
    "ARC": ("RF_FWD", "간헐적 아킹: 메인 식각 중 2~3초 동안 RF 전력 순간 급증 (웨이퍼 35%)"),
    "ENDPOINT": ("STEP_TIME", "종말점 검출 지연: 메인 식각이 평소보다 4초 길어짐"),
}
EPISODE_LEN = 40


@dataclass
class Wafer:
    wafer_id: str
    lot_id: str
    tool: str
    chamber: str
    seq: int                 # 챔버 누적 웨이퍼 번호
    since_pm: int            # PM 후 몇 번째 웨이퍼인가
    pm_count: int
    trace: np.ndarray        # (샘플 수, 센서 8)
    step_index: np.ndarray   # 샘플별 레시피 단계 번호 0/1/2
    fault: str | None = None
    fault_age: int = 0       # 이상 시작 후 몇 번째 웨이퍼인가


@dataclass
class Chamber:
    tool: str
    chamber: str
    offset: dict = field(default_factory=dict)


CHAMBERS = [
    Chamber("ETCH01", "PM1", {"DC_BIAS": 0.0, "ESC_TEMP": 0.0, "VALVE_POS": 0.0}),
    Chamber("ETCH01", "PM2", {"DC_BIAS": 12.0, "ESC_TEMP": 0.6, "VALVE_POS": 1.5}),
    Chamber("ETCH02", "PM1", {"DC_BIAS": -8.0, "ESC_TEMP": -0.4, "VALVE_POS": -1.0}),
    Chamber("ETCH02", "PM2", {"DC_BIAS": 5.0, "ESC_TEMP": 0.3, "VALVE_POS": 0.8}),
]


def seasoning(since_pm):
    """PM 후 시즈닝 진행도 (0 → 1).
    초반에는 챔버 벽 코팅이 빠르게 자리 잡고(로그 성분), 이후에는 폴리머가 꾸준히 쌓인다(선형 성분)."""
    x = np.asarray(since_pm, dtype=float)
    return 0.4 * np.log1p(x) / np.log1p(PM_EVERY) + 0.6 * x / PM_EVERY


def make_wafer(rng: np.random.Generator, ch: Chamber, seq: int, fault: str | None = None,
               fault_age: int = 0) -> Wafer:
    since_pm = seq % PM_EVERY
    s = seasoning(since_pm)
    u, m, w = rng.normal(size=3)              # 숨은 요인: 펌프, RF 정합, 웨이퍼 온도
    main_len = int(round(40 + rng.normal(0, 0.8)))
    if fault == "ENDPOINT":
        main_len += 4
    lens = [10, main_len, 15]
    n = sum(lens)
    step_idx = np.repeat(np.arange(3), lens)
    tr = np.zeros((n, len(SENSORS)))
    t_in_step = np.concatenate([np.arange(L) for L in lens])
    o = ch.offset
    leak = 2.2 if fault == "LEAK" else 0.0
    for k, (name, _) in enumerate(STEPS):
        sl = step_idx == k
        L = sl.sum()
        p_set, rf_set, cf4_set = SETPOINT[name]
        settle = np.exp(-t_in_step[sl] / 2.5)                       # 단계 전환 직후 과도 응답
        tr[sl, 0] = p_set + 3.0 * settle + rng.normal(0, 0.15, L)   # 압력: 제어됨
        valve = 30 + o.get("VALVE_POS", 0) + 2.0 * u - (p_set - 40) * 0.4 + leak
        tr[sl, 1] = valve + rng.normal(0, 0.25, L)
        tr[sl, 2] = 120 + 6.0 * u + rng.normal(0, 0.8, L)           # 포어라인: u에만 반응
        rf = np.full(L, rf_set) * (1 - 0.6 * settle) if rf_set else np.zeros(L)
        tr[sl, 3] = rf + (rng.normal(0, 1.5, L) if rf_set else 0)
        refl = (4 + 0.6 * m + 1.5 * s) * (rf_set / 500) + rng.normal(0, 0.15, L)
        tr[sl, 4] = np.maximum(refl, 0)
        bias = -(0.70 * rf_set) - 25 * s - o.get("DC_BIAS", 0) - 3.0 * m * (rf_set / 500)
        tr[sl, 5] = bias + rng.normal(0, 2.0, L)
        cf4 = cf4_set * (0.98 if fault == "MFC_DRIFT" else 1.0)
        tr[sl, 6] = cf4 + 0.25 * rng.normal() + rng.normal(0, 0.2, L)
        tr[sl, 7] = 40 + o.get("ESC_TEMP", 0) + 0.4 * w + 0.8 * s + rng.normal(0, 0.08, L)
    if fault == "RF_MATCH":
        ramp = min(1.0, (fault_age + 1) / EPISODE_LEN) * 3.0
        tr[:, 4] += ramp * (tr[:, 3] / 500)
    if fault == "TEMP_BIAS":
        tr[:, 7] += 1.2
    if fault == "ARC" and rng.random() < 0.35:
        main = np.flatnonzero(step_idx == 1)
        start = rng.integers(main[5], main[-5])
        tr[start:start + rng.integers(2, 4), 3] += 80
    wid = f"{ch.tool}-{ch.chamber}-{seq:05d}"
    return Wafer(wid, f"L{seq // 25:04d}", ch.tool, ch.chamber, seq, since_pm, seq // PM_EVERY,
                 tr, step_idx, fault, fault_age)


def fault_schedule(rng: np.random.Generator, start: int, end: int,
                   gap: int = 60) -> list[tuple[int, str]]:
    """[start, end) 구간에 이상 6종을 한 번씩, 겹치지 않게 배치한다."""
    names = list(FAULTS)
    rng.shuffle(names)
    slots = (end - start) // len(names)
    out = []
    for i, f in enumerate(names):
        lo = start + i * slots + gap // 2
        hi = max(lo + 1, start + (i + 1) * slots - EPISODE_LEN - gap // 2)
        out.append((int(rng.integers(lo, hi)), f))
    return out


def generate(seed: int = 0, train: int = 600, total: int = 1800) -> list[Wafer]:
    """챔버 4개 × total장. 앞 train장은 정상(학습용), 이후 구간에 이상 6종을 넣는다."""
    rng = np.random.default_rng(seed)
    wafers = []
    for ch in CHAMBERS:
        sched = fault_schedule(rng, train, total)
        active = {}
        for st, f in sched:
            for k in range(EPISODE_LEN):
                active[st + k] = (f, k)
        for seq in range(total):
            f, age = active.get(seq, (None, 0))
            wafers.append(make_wafer(rng, ch, seq, f, age))
    return wafers


def to_payload(w: Wafer, with_label: bool = True) -> dict:
    """수집 API(POST /api/v1/traces) 요청 본문 형식."""
    p = {"wafer_id": w.wafer_id, "lot_id": w.lot_id, "tool": w.tool, "chamber": w.chamber,
         "recipe": "ET-GATE", "seq": int(w.seq), "since_pm": int(w.since_pm),
         "samples": {s: np.round(w.trace[:, i], 4).tolist() for i, s in enumerate(SENSORS)},
         "step_index": w.step_index.tolist()}
    if with_label and w.fault:
        p["label"] = w.fault      # 시뮬레이션 정답(화면 확인용). 실제 설비 데이터에는 없다.
    return p
