"""FDC → MES 끝에서 끝까지: 두 서비스를 따로 띄우고 장애 프록시를 사이에 둔다.

mini-fab-mes 저장소가 옆 폴더(또는 MES_REPO)에 없으면 건너뛴다.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e2e", ROOT / "scripts" / "e2e_with_mes.py")
e2e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2e)

pytestmark = pytest.mark.skipif(not (e2e.MES_REPO / "run.py").exists(), reason="mini-fab-mes 저장소 없음")


@pytest.fixture(scope="module")
def result():
    return e2e.run()


def test_same_lot_flows_from_fdc_alarm_to_mes_hold(result):
    s = result["scenes"][0]
    assert s["fdc"]["level"] == 2 and set(s["fdc"]["top_sensors"]) == {"VALVE_POS", "FORELINE"}
    assert s["mes_before"] == "RUNNING"
    assert s["mes_after_event"].startswith("RUNNING + FDC")          # 가공 중이라 퓨처 홀드
    assert s["mes_after_trackout"].startswith("HOLD")
    assert "FDC" in s["mes_tool"]                                      # 그 설비는 투입 금지
    events = [h["event"] for h in result["check"]["lot_a_history"]]
    assert events.index("FUTURE_HOLD") < events.index("TRACK_OUT") < events.index("HOLD")


def test_outage_keeps_event_and_resends(result):
    s = result["scenes"][1]
    assert s["sent_while_down"] == 0 and s["pending_while_down"] == 1
    assert s["sent_after_recovery"] == 1 and s["pending_after"] == 0


def test_lost_response_is_resent_but_processed_once(result):
    s = result["scenes"][2]
    assert s["sent_when_response_lost"] == 0 and s["pending_after_lost"] == 1
    assert s["sent_on_retry"] == 1 and s["mes_said_duplicate"] == 1


def test_no_missing_events_and_no_duplicate_holds(result):
    c = result["check"]
    assert c["fdc_pending"] == 0 and c["missing"] == 0
    assert c["duplicate_holds"] == 0 and all(n == 1 for n in c["holds_per_lot"].values())
