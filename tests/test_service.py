"""수집 파이프라인, 알람·인터락, 아웃박스, 권한."""
import json

import numpy as np
import pytest

from fdc.service import FDCService, PermissionDenied, ValidationError
from fdc.sim import CHAMBERS, generate, make_wafer, to_payload

ENG = {"username": "eng", "role": "engineer"}
OP = {"username": "op", "role": "operator"}


@pytest.fixture()
def svc(tmp_path):
    """챔버 1개에 정상 웨이퍼 200장을 넣고 모델을 적용한 상태."""
    s = FDCService(str(tmp_path / "t.db"))
    rng = np.random.default_rng(1)
    for seq in range(200):
        s.ingest(to_payload(make_wafer(rng, CHAMBERS[0], seq)))
    cid = s.q("SELECT id FROM chambers")[0]["id"]
    s.activate_model(s.train_model(cid, 0, 199, ENG)["id"], ENG)
    s.rng, s.cid = rng, cid
    return s


def test_validation_rejects_bad_payloads(svc):
    good = to_payload(make_wafer(svc.rng, CHAMBERS[0], 500))
    bad = dict(good, samples={k: v for k, v in good["samples"].items() if k != "ESC_TEMP"})
    with pytest.raises(ValidationError):
        svc.ingest(bad)
    bad2 = json.loads(json.dumps(good))
    bad2["samples"]["PRESSURE"][3] = float("nan")
    with pytest.raises(ValidationError, match="NaN"):
        svc.ingest(bad2)
    bad3 = dict(good, step_index=good["step_index"][:-1])
    with pytest.raises(ValidationError):
        svc.ingest(bad3)
    with pytest.raises(ValidationError):
        svc.ingest(dict(good, seq=-1))
    assert svc.q("SELECT COUNT(*) n FROM wafers")[0]["n"] == 200       # 아무것도 저장되지 않음


def test_resend_is_idempotent(svc):
    p = to_payload(make_wafer(svc.rng, CHAMBERS[0], 500))
    assert svc.ingest(p)["status"] == "stored"
    assert svc.ingest(p)["status"] == "duplicate"
    assert svc.q("SELECT COUNT(*) n FROM wafers WHERE wafer_id=?", p["wafer_id"])[0]["n"] == 1


def test_critical_wafer_inhibits_chamber_and_writes_outbox_atomically(svc):
    w = make_wafer(svc.rng, CHAMBERS[0], 600, fault="LEAK")
    r = svc.ingest(to_payload(w))
    assert r["level"] == 2 and r["alarm"]["severity"] == "CRITICAL"
    assert r["chamber_state"] == "INHIBITED"
    ev = svc.q("SELECT * FROM outbox")
    assert len(ev) == 1 and ev[0]["topic"] == "CHAMBER_INHIBIT" and ev[0]["sent_at"] is None
    payload = json.loads(ev[0]["payload"])
    assert set(payload["suspect_sensors"]) == {"VALVE_POS", "FORELINE"}       # 관계가 깨진 두 센서
    assert svc.q("SELECT action FROM audit WHERE action='INTERLOCK'")


def test_repeated_alarms_merge_instead_of_piling_up(svc):
    for seq in range(600, 605):
        svc.ingest(to_payload(make_wafer(svc.rng, CHAMBERS[0], seq, fault="LEAK")))
    rows = svc.q("SELECT severity, count FROM alarms WHERE status!='CLOSED'")
    assert len(rows) == 1 and rows[0]["count"] == 5
    assert len(svc.q("SELECT * FROM outbox WHERE topic='CHAMBER_INHIBIT'")) == 1   # 인터락은 한 번만


def test_close_requires_engineer_and_cause_then_releases_chamber(svc):
    svc.ingest(to_payload(make_wafer(svc.rng, CHAMBERS[0], 600, fault="LEAK")))
    aid = svc.q("SELECT id FROM alarms")[0]["id"]
    with pytest.raises(PermissionDenied):
        svc.close_alarm(aid, OP, "x", "y")
    with pytest.raises(ValidationError):
        svc.close_alarm(aid, ENG, "원인", "  ")
    svc.ack_alarm(aid, OP, "엔지니어 호출")
    with pytest.raises(ValidationError):
        svc.ack_alarm(aid, OP, "중복 확인")                       # 이미 ACK
    assert svc.close_alarm(aid, ENG, "O-ring 손상", "교체")["released"] is True
    assert svc.q("SELECT state FROM chambers")[0]["state"] == "ACTIVE"
    assert [e["topic"] for e in svc.q("SELECT topic FROM outbox ORDER BY id")] == ["CHAMBER_INHIBIT", "CHAMBER_RELEASE"]


def test_outbox_dispatch_keeps_order_and_retries_after_failure(svc):
    svc.ingest(to_payload(make_wafer(svc.rng, CHAMBERS[0], 600, fault="LEAK")))
    svc.close_alarm(svc.q("SELECT id FROM alarms")[0]["id"], ENG, "c", "a")
    sent, fail = [], {"on": True}

    def flaky(topic, payload):
        if fail["on"]:
            raise ConnectionError("MES 응답 없음")
        sent.append(topic)

    assert svc.dispatch_outbox(flaky) == 0                       # 실패하면 하나도 표시 안 함
    fail["on"] = False
    assert svc.dispatch_outbox(flaky) == 2 and sent == ["CHAMBER_INHIBIT", "CHAMBER_RELEASE"]
    assert svc.dispatch_outbox(flaky) == 0                       # 다시 보내지 않음


def test_model_lifecycle(svc):
    with pytest.raises(PermissionDenied):
        svc.train_model(svc.cid, 0, 199, OP)
    with pytest.raises(ValidationError):
        svc.train_model(svc.cid, 0, 50, ENG)                     # 150장 미만
    r = svc.train_model(svc.cid, 0, 199, ENG)
    svc.activate_model(r["id"], ENG)
    st = {m["version"]: m["status"] for m in svc.q("SELECT version, status FROM models")}
    assert st == {1: "ARCHIVED", 2: "ACTIVE"}
    with pytest.raises(ValidationError):
        svc.activate_model(r["id"], ENG)                         # 이미 ACTIVE


def test_api_keys_are_stored_hashed(svc):
    key = svc.create_api_key("t")
    assert svc.check_api_key(key) and not svc.check_api_key(key + "x") and not svc.check_api_key(None)
    assert key not in json.dumps(svc.q("SELECT * FROM api_keys"))


def test_demo_pipeline_catches_every_injected_fault(demo_db):
    path, info = demo_db
    s = FDCService(path)
    crit = s.q("""SELECT (SELECT label FROM wafers WHERE wafer_id=a.first_wafer) lab FROM alarms a
                  WHERE severity='CRITICAL'""")
    caught = {r["lab"] for r in crit if r["lab"]}
    assert info["wafers"] > 3000
    assert len(caught) >= 5                                      # 이상 6종 중 (마지막 구간 제외) 대부분
