"""웹 화면, 로그인, 역할, CSRF, API."""
import re

import pytest

from fdc.demo import DEMO_USERS
from fdc.sim import CHAMBERS, make_wafer, to_payload
from web.app import create_app


@pytest.fixture(scope="module")
def app(demo_db):
    path, info = demo_db
    a = create_app(path, secret="test")
    a.config["API_KEY"] = info["api_key"]
    return a


def login(client, role):
    client.get("/login")
    with client.session_transaction() as s:
        csrf = s["csrf"]
    u, pw = DEMO_USERS[role]
    return client.post("/login", data={"username": u, "password": pw, "csrf": csrf})


def csrf_of(client):
    with client.session_transaction() as s:
        return s["csrf"]


def test_pages_need_login(app):
    c = app.test_client()
    assert c.get("/").status_code == 302


@pytest.mark.parametrize("path", ["/", "/alarms", "/alarms?status=all", "/models", "/evaluation", "/chambers/1"])
def test_pages_render_for_operator(app, path):
    c = app.test_client()
    login(c, "operator")
    r = c.get(path)
    assert r.status_code == 200, path


def test_wafer_detail_page(app):
    c = app.test_client()
    login(c, "engineer")
    wid = app.config["SVC"].q("SELECT wafer_id FROM wafers WHERE level=2 LIMIT 1")[0]["wafer_id"]
    html = c.get(f"/wafers/{wid}").get_data(as_text=True)
    assert "센서별 기여도" in html and html.count("<svg") >= 9


def test_operator_cannot_see_audit_or_close(app):
    c = app.test_client()
    login(c, "operator")
    assert c.get("/audit").status_code == 403
    assert c.post("/alarms/1/close", data={"csrf": csrf_of(c), "cause": "a", "action": "b"}).status_code == 403


def test_post_without_csrf_rejected(app):
    c = app.test_client()
    login(c, "engineer")
    assert c.post("/alarms/1/ack", data={"note": "x"}).status_code == 400


def test_failed_login_is_audited(app):
    c = app.test_client()
    c.get("/login")
    c.post("/login", data={"username": "engineer", "password": "wrong", "csrf": csrf_of(c)})
    assert app.config["SVC"].q("SELECT 1 FROM audit WHERE action='LOGIN_FAIL'")


def test_ingest_api(app):
    c = app.test_client()
    p = to_payload(make_wafer(__import__("numpy").random.default_rng(9), CHAMBERS[3], 5000))
    assert c.post("/api/v1/traces", json=p).status_code == 401
    h = {"X-API-Key": app.config["API_KEY"]}
    r = c.post("/api/v1/traces", json=p, headers=h)
    assert r.status_code == 201 and r.get_json()["level"] is not None
    assert c.post("/api/v1/traces", json=p, headers=h).status_code == 200           # 중복
    bad = dict(p, wafer_id="X1", samples={})
    r = c.post("/api/v1/traces", json=bad, headers=h)
    assert r.status_code == 422 and r.get_json()["error"]["details"]
    assert c.get(f"/api/v1/wafers/{p['wafer_id']}", headers=h).status_code == 200
    assert c.get("/api/v1/wafers/NOPE", headers=h).status_code == 404
