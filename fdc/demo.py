"""데모 데이터 만들기: 챔버 4개에서 웨이퍼를 순서대로 흘려보내며 실제 운영 흐름을 재현한다.

1. 처음 600장(챔버당)은 모델 없이 수집만 한다.
2. 엔지니어가 챔버별 후보 모델을 학습하고 적용한다.
3. 이후 웨이퍼는 실시간 점수 → 경고/심각 알람 → 인터락. 인터락된 챔버에는 웨이퍼가 들어가지 않는다.
4. 엔지니어가 15장쯤 뒤 원인을 조치하고 알람을 종료하면 인터락이 풀리고, 고친 이상은 사라진다.
5. 아웃박스 이벤트를 MES 전송기로 보낸다.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta

import numpy as np

from .service import FDCService
from .sim import CHAMBERS, FAULTS, generate, make_wafer, to_payload

DEMO_USERS = {"operator": ("operator", "operator!23"), "engineer": ("engineer", "engineer!23"),
              "admin": ("admin", "admin!23")}
CAUSE = {
    "LEAK": ("뷰포트 O-ring 손상으로 진공 누설", "O-ring 교체, 헬륨 리크 테스트 통과"),
    "RF_MATCH": ("RF 매처 가변 커패시터 마모", "매처 커패시터 교체, 정합 위치 재보정"),
    "MFC_DRIFT": ("CF4 MFC 영점 드리프트", "MFC 교정, ROR 유량 검증 통과"),
    "TEMP_BIAS": ("정전척 온도 센서 열화", "온도 센서 교체, 기준 온도계와 교차 검증"),
    "ARC": ("상부 전극 표면 손상으로 아킹", "전극 교체, 챔버 시즈닝 25장"),
    "ENDPOINT": ("EPD 광학 창 오염", "광학 창 세정, EPD 신호 재확인"),
}


def build(db_path: str, seed: int = 7, total: int = 1400, train: int = 600, close_after: int = 15,
          leave_open_after: int | None = None, verbose: bool = True) -> dict:
    for ext in ("", "-wal", "-shm"):
        if os.path.exists(db_path + ext):
            os.remove(db_path + ext)
    clock = {"seq": 0}
    base = datetime(2026, 12, 14, 6, 0)
    svc = FDCService(db_path, clock=lambda: (base + timedelta(minutes=3 * clock["seq"])).strftime("%Y-%m-%d %H:%M:%S"))
    for role, (u, pw) in DEMO_USERS.items():
        svc.create_user(u, pw, role)
    key = svc.create_api_key("collector-demo")
    eng = {"username": "engineer", "role": "engineer"}
    op = {"username": "operator", "role": "operator"}
    rng = np.random.default_rng(seed + 99)
    wafers = generate(seed=seed, train=train, total=total)
    by_ch = {(c.tool, c.chamber): [w for w in wafers if (w.tool, w.chamber) == (c.tool, c.chamber)] for c in CHAMBERS}
    leave_open_after = leave_open_after if leave_open_after is not None else total - 60
    repaired: dict[tuple, set] = {k: set() for k in by_ch}
    pending_close: dict[tuple, int] = {}
    t0 = time.time()
    n = 0
    for seq in range(total):
        clock["seq"] = seq                     # 챔버마다 웨이퍼 1장을 3분에 처리한다고 가정
        if seq == train:                       # 2단계: 모델 학습·적용
            for c in svc.q("SELECT * FROM chambers ORDER BY id"):
                r = svc.train_model(c["id"], 0, train - 1, eng)
                svc.activate_model(r["id"], eng)
                if verbose:
                    print(f"  {c['tool']}/{c['chamber']} 모델 v{r['version']}: PC {r['k']}개, "
                          f"검증 오경보율 {r['val_far'] * 100:.1f}%")
        for k, ws in by_ch.items():
            ch_state = svc.q("SELECT id, state FROM chambers WHERE tool=? AND chamber=?", *k)
            if ch_state and ch_state[0]["state"] == "INHIBITED":
                due = pending_close.get(k)
                if due is not None and seq >= due:          # 엔지니어 조치 완료 → 알람 종료 → 인터락 해제
                    for a in svc.q("SELECT * FROM alarms WHERE chamber_id=? AND status!='CLOSED' ORDER BY id",
                                   ch_state[0]["id"]):
                        label = svc.q("SELECT label FROM wafers WHERE wafer_id=?", a["last_wafer"])[0]["label"]
                        cause, action = CAUSE.get(label, ("오경보: 점검 결과 이상 없음", "모니터링 지속"))
                        if a["status"] == "OPEN":
                            svc.ack_alarm(a["id"], op, "엔지니어 호출")
                        svc.close_alarm(a["id"], eng, cause, action)
                        if label:
                            repaired[k].add(label)
                    pending_close.pop(k)
                else:
                    continue                                # 인터락 중: 웨이퍼 투입 없음
            w = ws[seq]
            if w.fault in repaired[k]:                      # 이미 고친 이상은 다시 나타나지 않는다
                ch_obj = next(c for c in CHAMBERS if (c.tool, c.chamber) == k)
                w = make_wafer(rng, ch_obj, seq)
            res = svc.ingest(to_payload(w))
            n += 1
            if res.get("chamber_state") == "INHIBITED" and k not in pending_close and seq < leave_open_after:
                pending_close[k] = seq + close_after
    elapsed = time.time() - t0
    sent = []
    svc.dispatch_outbox(lambda topic, payload: sent.append((topic, payload)))
    if verbose:
        print(f"  웨이퍼 {n:,}장 수집·점수 {elapsed:.1f}초 ({n / elapsed:.0f}장/초), MES 이벤트 {len(sent)}건 전송")
    return {"api_key": key, "wafers": n, "seconds": elapsed, "events_sent": len(sent)}
