"""FDC → MES 끝에서 끝까지 연동 검증.

mini-fab-mes 저장소가 옆 폴더에 있어야 한다 (환경변수 MES_REPO로 바꿀 수 있음).

    python scripts/e2e_with_mes.py              # 검증 + docs/e2e_result.json
    python scripts/e2e_with_mes.py --capture    # 화면 캡처까지 (Playwright 필요)

장면
  ① 이상 발견   : MES에서 지금 식각 중인 LOT을 골라, 그 LOT의 웨이퍼에 진공 누설을 넣는다.
                  FDC가 판정 → 챔버 인터락 → outbox에 CHAMBER_INHIBIT(같은 LOT ID).
  ② 생산 영향   : 이벤트가 MES에 도착 → 가공 중이라 퓨처 홀드 → 트랙아웃 순간 HOLD. 그 설비는 투입 금지.
  ③ 통신 장애   : (a) 연결 끊김: 전송 실패 → 이벤트는 outbox에 남음 → 복구 후 재전송
                  (b) 응답 유실: MES는 처리했는데 응답이 사라짐 → FDC는 실패로 보고 재전송
                      → MES가 event_id로 중복을 알아보고 두 번 처리하지 않음
  마지막에 FDC outbox와 MES 수신 기록, MES LOT 이력을 대조해 누락·중복을 센다.

FDC와 MES 사이에 장애를 흉내 내는 작은 프록시를 둔다(정상 / 연결 끊김 / 응답 유실).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdc.demo import build  # noqa: E402
from fdc.mes_client import MESClient  # noqa: E402
from fdc.service import FDCService  # noqa: E402
from fdc.sim import CHAMBERS, make_wafer, to_payload  # noqa: E402

MES_REPO = Path(os.environ.get("MES_REPO", ROOT.parent / "mini-fab-mes"))
ENG = {"username": "engineer", "role": "engineer"}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class FaultProxy(ThreadingHTTPServer):
    """FDC와 MES 사이의 네트워크 흉내. mode: pass / down(연결 끊김) / drop_response(처리 후 응답 유실)."""
    daemon_threads = True

    def __init__(self, port: int, target_port: int):
        self.mode, self.target_port = "pass", target_port
        super().__init__(("127.0.0.1", port), _ProxyHandler)


class _ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _forward(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        if self.server.mode == "down":
            self.close_connection = True
            return                                         # 응답 없이 끊음
        c = http.client.HTTPConnection("127.0.0.1", self.server.target_port, timeout=10)
        c.request(self.command, self.path, body=body,
                  headers={k: v for k, v in self.headers.items() if k.lower() != "host"})
        r = c.getresponse()
        data = r.read()
        if self.server.mode == "drop_response":
            self.close_connection = True
            return                                         # MES는 처리했지만 응답이 사라짐
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _forward


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        return json.loads(r.read().decode())


def start_mes(port: int, db: str) -> subprocess.Popen:
    if not (MES_REPO / "run.py").exists():
        raise FileNotFoundError(f"mini-fab-mes 저장소가 없음: {MES_REPO}")
    proc = subprocess.Popen([sys.executable, "run.py", "serve", "--speed", "30", "--warm-days", "3",
                             "--port", str(port), "--db", db], cwd=MES_REPO,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(150):
        try:
            get(port, "/api/snapshot")
            return proc
        except Exception:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("MES 서버가 뜨지 않음")


def wait_running_lot(port: int, tools: list[str], exclude: set, timeout: float = 30) -> tuple[str, str]:
    end = time.time() + timeout
    while time.time() < end:
        s = get(port, "/api/snapshot")
        for t in s["tools"]:
            if t["tool_id"] in tools and t["state"] == "RUN" and t["lots"] and not t["inhibited"]:
                lot = t["lots"][0]
                if lot not in exclude:
                    return lot, t["tool_id"]
        time.sleep(0.2)
    raise TimeoutError("식각 중인 LOT을 찾지 못함")


def wait_lot_state(port: int, lot_id: str, state: str, timeout: float = 30) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        live = get(port, f"/api/lots/{lot_id}")["live"]
        if live and live["state"] == state:
            return live
        time.sleep(0.2)
    raise TimeoutError(f"{lot_id}가 {state}가 되지 않음")


def inject_leak(svc: FDCService, rng, tool: str, lot_id: str) -> dict:
    """그 설비의 가동 중인 챔버에 누설 웨이퍼를 넣어 인터락이 걸릴 때까지 (최대 3장)."""
    ch_rows = svc.q("SELECT * FROM chambers WHERE tool=? ORDER BY chamber", tool)
    for ch in ch_rows:                                    # 남아 있던 인터락은 먼저 정리
        if ch["state"] == "INHIBITED":
            for a in svc.q("SELECT id FROM alarms WHERE chamber_id=? AND status!='CLOSED'", ch["id"]):
                svc.close_alarm(a["id"], ENG, "데모 준비", "이전 데모 알람 정리")
    ch = ch_rows[0]
    obj = next(c for c in CHAMBERS if (c.tool, c.chamber) == (tool, ch["chamber"]))
    seq = svc.q("SELECT MAX(seq) m FROM wafers WHERE chamber_id=?", ch["id"])[0]["m"] + 1
    for k in range(3):
        w = make_wafer(rng, obj, seq + k, fault="LEAK")
        p = to_payload(w)
        p["lot_id"] = lot_id
        p["wafer_id"] = f"{tool}-{ch['chamber']}-{seq + k:05d}"
        res = svc.ingest(p)
        if res.get("chamber_state") == "INHIBITED":
            return {"wafer_id": p["wafer_id"], "chamber": f"{tool}/{ch['chamber']}", "result": res,
                    "chamber_id": ch["id"]}
    raise RuntimeError("인터락이 걸리지 않음")


def pending(svc, start_id=0) -> int:
    return svc.q("SELECT COUNT(*) n FROM outbox WHERE sent_at IS NULL AND id>?", start_id)[0]["n"]


def run(capture: bool = False, keep: bool = False) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="e2e_"))
    fdc_db, mes_db = str(tmp / "fdc.db"), str(tmp / "mes.db")
    build(fdc_db, seed=7, total=1200, verbose=False)
    svc = FDCService(fdc_db)
    with svc.tx() as c:                                    # 데모 단계의 이벤트는 이미 처리된 것으로 본다
        c.execute("UPDATE outbox SET sent_at='demo' WHERE sent_at IS NULL")
    start_id = svc.q("SELECT COALESCE(MAX(id), 0) m FROM outbox")[0]["m"]   # 이번 검증에서 생긴 이벤트만 센다
    mes_port, proxy_port = free_port(), free_port()
    mes = start_mes(mes_port, mes_db)
    proxy = FaultProxy(proxy_port, mes_port)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    client = MESClient(f"http://127.0.0.1:{proxy_port}", timeout=3)
    rng = np.random.default_rng(2026)
    out: dict = {"scenes": []}
    used: set = set()
    try:
        # ① 이상 발견 → ② 생산 영향
        lot_a, tool_a = wait_running_lot(mes_port, ["ETCH01", "ETCH02"], used)
        used.add(lot_a)
        before = get(mes_port, f"/api/lots/{lot_a}")["live"]
        hit = inject_leak(svc, rng, tool_a, lot_a)
        sent = svc.dispatch_outbox(client)
        after_event = get(mes_port, f"/api/lots/{lot_a}")["live"]
        held = wait_lot_state(mes_port, lot_a, "HOLD")
        out["scenes"].append({
            "scene": "① 이상 발견 → ② 생산 영향", "lot_id": lot_a, "tool": tool_a, "fdc_wafer": hit["wafer_id"],
            "fdc": {"level": hit["result"]["level"], "spe_ratio": hit["result"]["spe_ratio"],
                    "top_sensors": [s for s, _ in hit["result"]["top_sensors"][:2]]},
            "mes_before": before["state"], "mes_after_event": f"{after_event['state']} + {after_event['hold']}",
            "mes_after_trackout": f"{held['state']} (스텝 {before['step'] + 1} → {held['step'] + 1})",
            "events_sent": sent})
        tool_inhibited = next(t for t in get(mes_port, "/api/snapshot")["tools"] if t["tool_id"] == tool_a)["inhibited"]
        out["scenes"][-1]["mes_tool"] = f"{tool_a}: {tool_inhibited}"

        # ③-a 연결 끊김 → 재전송
        other = "ETCH02" if tool_a == "ETCH01" else "ETCH01"
        lot_b, tool_b = wait_running_lot(mes_port, [other], used)
        used.add(lot_b)
        inject_leak(svc, rng, tool_b, lot_b)
        proxy.mode = "down"
        sent_down = svc.dispatch_outbox(client)
        pend_down = pending(svc, start_id)
        proxy.mode = "pass"
        sent_up = svc.dispatch_outbox(client)
        out["scenes"].append({"scene": "③-a 연결 끊김 후 복구", "lot_id": lot_b, "tool": tool_b,
                              "sent_while_down": sent_down, "pending_while_down": pend_down,
                              "sent_after_recovery": sent_up, "pending_after": pending(svc, start_id)})

        # 첫 챔버 알람 종료 → CHAMBER_RELEASE → 설비 투입 재개
        for a in svc.q("SELECT id FROM alarms WHERE chamber_id=? AND status!='CLOSED'", hit["chamber_id"]):
            svc.close_alarm(a["id"], ENG, "뷰포트 O-ring 손상으로 진공 누설", "O-ring 교체, 리크 테스트 통과")
        svc.dispatch_outbox(client)

        # ③-b 응답 유실 → 재전송 → 중복 판별
        lot_c, tool_c = wait_running_lot(mes_port, [tool_a], used)
        used.add(lot_c)
        inject_leak(svc, rng, tool_c, lot_c)
        proxy.mode = "drop_response"
        sent_drop = svc.dispatch_outbox(client)
        pend_drop = pending(svc, start_id)
        proxy.mode = "pass"
        sent_retry = svc.dispatch_outbox(client)
        dup_seen = [e for e in client.log if e["ok"] and e.get("duplicate")]
        out["scenes"].append({"scene": "③-b 응답 유실 후 재전송", "lot_id": lot_c, "tool": tool_c,
                              "sent_when_response_lost": sent_drop, "pending_after_lost": pend_drop,
                              "sent_on_retry": sent_retry, "mes_said_duplicate": len(dup_seen)})
        wait_lot_state(mes_port, lot_c, "HOLD")

        # 대조: FDC outbox ↔ MES 수신 기록 ↔ MES LOT 이력
        fdc_events = [json.loads(r["payload"]) | {"topic": r["topic"]}
                      for r in svc.q("SELECT topic, payload FROM outbox WHERE id>? ORDER BY id", start_id)]
        mes_events = get(mes_port, "/api/v1/fdc-events")
        mes_ids = [e["event_id"] for e in mes_events]
        time.sleep(1.0)                                   # MES 이력 기록(0.5초 주기)이 DB에 쓰일 때까지
        con = sqlite3.connect(mes_db)
        holds = {lot: con.execute("SELECT COUNT(*) FROM lot_history WHERE lot_id=? AND event='HOLD' "
                                  "AND detail LIKE 'FDC%'", (lot,)).fetchone()[0] for lot in (lot_a, lot_b, lot_c)}
        history_a = [{"event": r[0], "step": r[1] + 1, "detail": r[2]} for r in con.execute(
            "SELECT event, step, detail FROM lot_history WHERE lot_id=? ORDER BY id DESC LIMIT 5", (lot_a,))][::-1]
        out["check"] = {
            "fdc_events": len(fdc_events), "fdc_pending": pending(svc, start_id),
            "mes_received": len(mes_ids), "mes_unique": len(set(mes_ids)),
            "missing": len({e["event_id"] for e in fdc_events} - set(mes_ids)),
            "redelivered": sum(1 for e in client.log if e["ok"] and e.get("duplicate")),
            "send_attempts": len(client.log), "failed_attempts": sum(not e["ok"] for e in client.log),
            "holds_per_lot": holds, "duplicate_holds": sum(max(0, n - 1) for n in holds.values()),
            "lot_a_history": history_a}
        if capture:
            out["images"] = capture_screens(fdc_db, mes_port, hit["wafer_id"], lot_a)
    finally:
        proxy.shutdown()
        mes.terminate()
        mes.wait(timeout=10)
    return out


def capture_screens(fdc_db: str, mes_port: int, wafer_id: str, lot_id: str) -> list[str]:
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server

    from fdc.demo import DEMO_USERS
    from web.app import create_app
    app = create_app(fdc_db, secret="e2e")
    port = free_port()
    srv = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    img = ROOT / "docs" / "images"
    names = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1400, "height": 760})
        pg.goto(f"http://127.0.0.1:{port}/login")
        u, pw = DEMO_USERS["engineer"]
        pg.fill("input[name=username]", u)
        pg.fill("input[name=password]", pw)
        pg.click("button")
        pg.goto(f"http://127.0.0.1:{port}/wafers/{wafer_id}")
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(img / "e2e_1_fdc_wafer.png"))
        names.append("e2e_1_fdc_wafer.png")
        pg.goto(f"http://127.0.0.1:{port}/")
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(img / "e2e_3_fdc_outbox.png"), clip={"x": 0, "y": 340, "width": 1400, "height": 330})
        names.append("e2e_3_fdc_outbox.png")
        pg.set_viewport_size({"width": 1500, "height": 900})
        pg.goto(f"http://127.0.0.1:{mes_port}/lots/{lot_id}")
        pg.wait_for_timeout(500)
        pg.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(img / "e2e_2_mes_lot.png"))
        names.append("e2e_2_mes_lot.png")
        b.close()
    srv.shutdown()
    return names


def to_markdown(r: dict) -> str:
    s1, s2, s3 = r["scenes"]
    c = r["check"]
    L = ["# FDC → MES 연동 검증 결과 (자동 생성)\n",
         "`python scripts/e2e_with_mes.py`로 다시 만들 수 있다. 두 서비스를 별도 프로세스로 띄우고, 사이에 장애 프록시를 둔다.\n",
         "## ① 이상 발견 → ② 생산 영향\n",
         "| 항목 | 값 |", "|---|---|",
         f"| LOT | **{s1['lot_id']}** (MES에서 {s1['tool']} 식각 중이던 LOT) |",
         f"| FDC 판정 | 웨이퍼 {s1['fdc_wafer']} · 심각(99.9% 초과) · SPE 한계의 {s1['fdc']['spe_ratio']:.1f}배 · 의심 센서 {', '.join(s1['fdc']['top_sensors'])} |",
         f"| MES 이벤트 전 | {s1['mes_before']} |",
         f"| MES 이벤트 직후 | {s1['mes_after_event']} |",
         f"| MES 트랙아웃 후 | {s1['mes_after_trackout']} |",
         f"| MES 설비 | {s1['mes_tool']} |", "",
         "LOT 이력 (마지막 5건)\n", "| 이벤트 | 스텝 | 내용 |", "|---|---|---|"]
    L += [f"| {h['event']} | {h['step']} | {h['detail'] or ''} |" for h in c["lot_a_history"]]
    L += ["", "## ③ 통신 장애와 복구\n", "| 상황 | LOT | 장애 중 전송 성공 | 장애 중 미전송 | 복구 후 전송 | MES의 중복 판별 |",
          "|---|---|---|---|---|---|",
          f"| 연결 끊김 | {s2['lot_id']} | {s2['sent_while_down']}건 | {s2['pending_while_down']}건 | {s2['sent_after_recovery']}건 | - |",
          f"| 응답 유실 (MES는 처리함) | {s3['lot_id']} | {s3['sent_when_response_lost']}건 | {s3['pending_after_lost']}건 | {s3['sent_on_retry']}건 | {s3['mes_said_duplicate']}건 |",
          "", "## 대조 결과\n", "| 항목 | 값 |", "|---|---|",
          f"| FDC가 만든 이벤트 | {c['fdc_events']}건 (미전송 {c['fdc_pending']}건) |",
          f"| 전송 시도 / 실패 | {c['send_attempts']}회 / {c['failed_attempts']}회 |",
          f"| MES가 받은 고유 이벤트 | {c['mes_unique']}건 |",
          f"| **누락** | **{c['missing']}건** |",
          f"| 같은 이벤트를 다시 받은 횟수 | {c['redelivered']}건 → MES가 모두 '이미 처리함'으로 응답, 상태 변경 없음 |",
          f"| **LOT별 FDC 홀드 횟수** | " + ", ".join(f"{k} {v}회" for k, v in c["holds_per_lot"].items()) +
          f" → 중복 홀드 **{c['duplicate_holds']}건** |"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", action="store_true")
    a = ap.parse_args()
    t = time.time()
    res = run(capture=a.capture)
    (ROOT / "docs" / "e2e_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "docs" / "E2E.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    print(f"{time.time() - t:.0f}초")
