"""아웃박스 이벤트를 MES로 보내는 HTTP 전송기.

전송은 '최소 1회'다. 응답을 못 받으면(타임아웃, 연결 끊김, 5xx) 실패로 보고 다음에 다시 보낸다.
그래서 MES가 처리는 했는데 응답만 잃어버린 경우 같은 이벤트가 두 번 갈 수 있다.
MES는 payload의 event_id로 이미 처리한 이벤트인지 판별해 두 번 처리하지 않는다.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class MESClient:
    def __init__(self, base_url: str, timeout: float = 3.0):
        self.url = base_url.rstrip("/") + "/api/v1/fdc-events"
        self.timeout = timeout
        self.log: list[dict] = []

    def __call__(self, topic: str, payload: dict) -> dict:
        body = json.dumps({"event_id": payload["event_id"], "topic": topic, "payload": payload}).encode()
        req = urllib.request.Request(self.url, data=body, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Idempotency-Key": payload["event_id"]})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                res = json.loads(r.read().decode())
        except Exception as e:                       # 연결 거부·끊김·타임아웃·HTTP 오류 모두 재시도 대상
            self.log.append({"event_id": payload["event_id"], "topic": topic, "ok": False,
                             "error": type(e).__name__})
            raise
        self.log.append({"event_id": payload["event_id"], "topic": topic, "ok": True,
                         "duplicate": res.get("duplicate"), "result": res})
        return res
