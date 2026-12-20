"""FDC 웹 화면과 REST API.

인증
- 사람: 세션 로그인, 역할 3단계(operator < engineer < admin). 화면의 POST는 CSRF 토큰 검사.
- 설비 수집기: X-API-Key 헤더. 키는 SHA-256 해시로만 저장한다.
"""
from __future__ import annotations

import functools
import json
import os
import secrets
import sys
from pathlib import Path

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request, send_from_directory,
                   session, url_for)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdc.charts import bar_chart, line_chart  # noqa: E402
from fdc.service import FDCService, PermissionDenied, ValidationError  # noqa: E402
from fdc.sim import FAULTS, SENSORS, STEPS, UNITS  # noqa: E402

LEVEL_NAME = {None: "모델 없음", 0: "정상", 1: "경고", 2: "심각"}


def create_app(db_path: str = "fdc.db", secret: str | None = None) -> Flask:
    app = Flask(__name__)
    app.secret_key = secret or os.environ.get("FDC_SECRET") or secrets.token_hex(16)
    svc = FDCService(db_path)
    app.config["SVC"] = svc

    # ------------------------------------------------------------ 인증
    def current_user():
        if "user" not in session:
            return None
        return session["user"]

    def login_required(role: str = "operator"):
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*a, **kw):
                user = current_user()
                if user is None:
                    return redirect(url_for("login", next=request.path))
                try:
                    svc.require(user["role"], role)
                except PermissionDenied as e:
                    return render_template("error.html", message=str(e)), 403
                g.user = user
                return fn(*a, **kw)
            return wrapper
        return deco

    def api_key_required(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            if not svc.check_api_key(request.headers.get("X-API-Key")):
                return jsonify({"error": {"status": 401, "message": "API 키가 없거나 틀림"}}), 401
            return fn(*a, **kw)
        return wrapper

    @app.before_request
    def csrf_protect():
        if request.method == "POST" and not request.path.startswith("/api/"):
            if not request.form.get("csrf") or request.form.get("csrf") != session.get("csrf"):
                abort(400, "CSRF 토큰 불일치")

    @app.context_processor
    def inject():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        open_crit = svc.q("SELECT COUNT(*) n FROM alarms WHERE status!='CLOSED' AND severity='CRITICAL'")[0]["n"]
        return {"user": current_user(), "csrf": session["csrf"], "LEVEL_NAME": LEVEL_NAME,
                "open_critical": open_crit, "FAULTS": FAULTS}

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            u = svc.check_login(request.form.get("username", ""), request.form.get("password", ""))
            with svc.tx() as c:
                svc.audit(c, request.form.get("username", "?")[:32], "LOGIN_OK" if u else "LOGIN_FAIL", "session")
            if u:
                session["user"] = u
                nxt = request.args.get("next", "/")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
            flash("아이디 또는 비밀번호가 틀렸습니다")
        return render_template("login.html")

    @app.post("/logout")
    def logout():
        session.pop("user", None)
        return redirect(url_for("login"))

    # ------------------------------------------------------------ 화면
    @app.get("/")
    @login_required()
    def dashboard():
        chambers = svc.q("SELECT * FROM chambers ORDER BY tool, chamber")
        for ch in chambers:
            ch["model"] = (svc.q("SELECT version, k, val_far FROM models WHERE chamber_id=? AND status='ACTIVE'",
                                 ch["id"]) or [None])[0]
            last = svc.q("SELECT * FROM wafers WHERE chamber_id=? ORDER BY seq DESC LIMIT 60", ch["id"])
            ch["last"] = last[0] if last else None
            ch["alarms"] = svc.q("SELECT severity, COUNT(*) n FROM alarms WHERE chamber_id=? AND status!='CLOSED' "
                                 "GROUP BY severity", ch["id"])
            lim = svc.q("SELECT lim_t2_99, lim_spe_99 FROM models WHERE chamber_id=? AND status='ACTIVE'", ch["id"])
            ratios = [max(w["t2"] / lim[0]["lim_t2_99"], w["spe"] / lim[0]["lim_spe_99"])
                      for w in reversed(last) if w["t2"] is not None] if lim else []
            ch["spark"] = line_chart([{"y": ratios, "color": "#495057", "width": 1.2}], w=300, h=70,
                                     limits=[{"y": 1.0, "label": "", "color": "#e03131"}]) if ratios else ""
        stats = svc.q("""SELECT COUNT(*) n, SUM(level>=1) warn, SUM(level=2) crit FROM wafers""")[0]
        alarms = svc.q("""SELECT a.*, c.tool, c.chamber FROM alarms a JOIN chambers c ON c.id=a.chamber_id
                          WHERE status!='CLOSED' ORDER BY a.id DESC LIMIT 12""")
        outbox = svc.q("SELECT * FROM outbox ORDER BY id DESC LIMIT 6")
        return render_template("dashboard.html", chambers=chambers, stats=stats, alarms=alarms, outbox=outbox,
                               loads=json.loads)

    @app.get("/chambers/<int:cid>")
    @login_required()
    def chamber(cid):
        ch = (svc.q("SELECT * FROM chambers WHERE id=?", cid) or [None])[0]
        if ch is None:
            abort(404)
        n = int(request.args.get("n", 300))
        rows = list(reversed(svc.q("SELECT wafer_id, seq, since_pm, t2, spe, level, label FROM wafers "
                                   "WHERE chamber_id=? AND t2 IS NOT NULL ORDER BY seq DESC LIMIT ?", cid, n)))
        model = (svc.q("SELECT * FROM models WHERE chamber_id=? AND status='ACTIVE'", cid) or [None])[0]
        charts = {}
        if rows and model:
            bands, marks, start = [], [], None
            for i, r in enumerate(rows):
                if r["label"] and start is None:
                    start = i
                if start is not None and (not r["label"] or i == len(rows) - 1):
                    bands.append({"x0": start, "x1": i, "color": "#fff3bf"})
                    start = None
                if r["since_pm"] == 0:
                    marks.append({"x": i, "label": "PM"})
            for key, lim99, lim999, name in (("t2", "lim_t2_99", "lim_t2_999", "Hotelling T²"),
                                             ("spe", "lim_spe_99", "lim_spe_999", "SPE (Q)")):
                ys = [r[key] for r in rows]
                dots = [(i, r[key]) for i, r in enumerate(rows) if r["level"] and r[key] > model[lim99]]
                charts[key] = line_chart(
                    [{"y": ys, "color": "#1f6feb", "dots": dots}], h=220, ylog=True, bands=bands, marks=marks,
                    title=f"{name} · 로그 축", limits=[{"y": model[lim99], "label": "99%", "color": "#f08c00"},
                                                    {"y": model[lim999], "label": "99.9%", "color": "#e03131"}],
                    xlabels=(f"seq {rows[0]['seq']}", f"seq {rows[-1]['seq']}"))
        recent = list(reversed(rows[-25:]))
        return render_template("chamber.html", ch=ch, charts=charts, recent=recent, model=model, n=n)

    @app.get("/wafers/<wafer_id>")
    @login_required()
    def wafer(wafer_id):
        w = svc.wafer_detail(wafer_id)
        if w is None:
            abort(404)
        band = svc.reference_band(w["chamber_id"])
        plots = []
        top = {s for s, _ in w["top_sensors"][:2]}
        for i, s in enumerate(SENSORS):
            series = [{"y": w["trace"][:, i].tolist(), "color": "#e03131" if s in top else "#1f6feb", "width": 1.6}]
            if band is not None:
                mu, sd = band
                series = [{"y": (mu[:, i] + 3 * sd[:, i]).tolist(), "color": "#adb5bd", "width": 1},
                          {"y": (mu[:, i] - 3 * sd[:, i]).tolist(), "color": "#adb5bd", "width": 1}] + series
            marks = [{"x": int((w["step_index"] < k).sum()), "label": STEPS[k][0]} for k in (1, 2)]
            plots.append((s, line_chart(series, w=440, h=150, marks=marks, title=f"{s} ({UNITS[s]})")))
        contrib = bar_chart(list(w.get("sensor_contrib", {}).items())[:6],
                            highlight=FAULTS[w["label"]][0] if w.get("label") in FAULTS else None) \
            if w.get("sensor_contrib") else ""
        return render_template("wafer.html", w=w, plots=plots, contrib=contrib, band=band is not None)

    @app.get("/alarms")
    @login_required()
    def alarms():
        status = request.args.get("status", "open")
        cond = "a.status!='CLOSED'" if status == "open" else "1=1"
        rows = svc.q(f"""SELECT a.*, c.tool, c.chamber FROM alarms a JOIN chambers c ON c.id=a.chamber_id
                         WHERE {cond} ORDER BY a.id DESC LIMIT 100""")
        return render_template("alarms.html", rows=rows, status=status, loads=json.loads)

    @app.post("/alarms/<int:aid>/ack")
    @login_required("operator")
    def alarm_ack(aid):
        try:
            svc.ack_alarm(aid, g.user, request.form.get("note", ""))
            flash(f"알람 {aid} 확인 처리")
        except ValidationError as e:
            flash(str(e))
        return redirect(request.referrer or url_for("alarms"))

    @app.post("/alarms/<int:aid>/close")
    @login_required("engineer")
    def alarm_close(aid):
        try:
            r = svc.close_alarm(aid, g.user, request.form.get("cause", ""), request.form.get("action", ""))
            flash(f"알람 {aid} 종료" + (" · 챔버 인터락 해제, MES에 CHAMBER_RELEASE 발행" if r["released"] else ""))
        except ValidationError as e:
            flash(str(e))
        return redirect(request.referrer or url_for("alarms"))

    @app.get("/models")
    @login_required()
    def models():
        rows = svc.q("""SELECT m.id, m.chamber_id, m.version, m.status, m.created_by, m.created_at, m.activated_by,
                        m.activated_at, m.train_from, m.train_to, m.n_train, m.k, m.explained, m.val_far,
                        m.lim_t2_99, m.lim_spe_99, c.tool, c.chamber FROM models m JOIN chambers c
                        ON c.id=m.chamber_id ORDER BY c.tool, c.chamber, m.version DESC""")
        chambers = svc.q("SELECT c.*, MAX(w.seq) max_seq FROM chambers c LEFT JOIN wafers w ON w.chamber_id=c.id "
                         "GROUP BY c.id ORDER BY tool, chamber")
        return render_template("models.html", rows=rows, chambers=chambers)

    @app.post("/models/train")
    @login_required("engineer")
    def model_train():
        try:
            r = svc.train_model(int(request.form["chamber_id"]), int(request.form["seq_from"]),
                                int(request.form["seq_to"]), g.user)
            flash(f"후보 모델 v{r['version']} 생성: 주성분 {r['k']}개, 검증 오경보율 {r['val_far'] * 100:.1f}%")
        except (ValidationError, ValueError, KeyError) as e:
            flash(f"학습 실패: {e}")
        return redirect(url_for("models"))

    @app.post("/models/<int:mid>/activate")
    @login_required("engineer")
    def model_activate(mid):
        try:
            svc.activate_model(mid, g.user)
            flash(f"모델 {mid} 적용")
        except ValidationError as e:
            flash(str(e))
        return redirect(url_for("models"))

    @app.get("/audit")
    @login_required("engineer")
    def audit():
        rows = svc.q("SELECT * FROM audit ORDER BY id DESC LIMIT 200")
        return render_template("audit.html", rows=rows)

    @app.get("/evaluation")
    @login_required()
    def evaluation():
        p = ROOT / "docs" / "results.json"
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        return render_template("evaluation.html", data=data)

    @app.get("/docs/images/<path:name>")
    def doc_image(name):
        return send_from_directory(ROOT / "docs" / "images", name)

    # ------------------------------------------------------------ API
    def err(status, message, errors=None):
        body = {"error": {"status": status, "message": message}}
        if errors:
            body["error"]["details"] = errors
        return jsonify(body), status

    @app.post("/api/v1/traces")
    @api_key_required
    def api_ingest():
        p = request.get_json(silent=True)
        if not isinstance(p, dict):
            return err(400, "JSON 본문이 필요함")
        try:
            res = svc.ingest(p)
        except ValidationError as e:
            return err(422, "입력 검증 실패", e.errors)
        return jsonify(res), (200 if res["status"] == "duplicate" else 201)

    @app.get("/api/v1/chambers")
    @api_key_required
    def api_chambers():
        return jsonify(svc.q("SELECT tool, chamber, state, inhibited_at FROM chambers ORDER BY tool, chamber"))

    @app.get("/api/v1/wafers/<wafer_id>")
    @api_key_required
    def api_wafer(wafer_id):
        w = svc.wafer_detail(wafer_id)
        if w is None:
            return err(404, "웨이퍼 없음")
        w.pop("trace"), w.pop("step_index")
        return jsonify(w)

    @app.get("/api/v1/outbox")
    @api_key_required
    def api_outbox():
        rows = svc.q("SELECT id, created_at, topic, payload, sent_at FROM outbox WHERE sent_at IS NULL ORDER BY id")
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return jsonify(rows)

    @app.errorhandler(404)
    def nf(_):
        if request.path.startswith("/api/"):
            return err(404, "없는 경로")
        return render_template("error.html", message="페이지를 찾을 수 없음"), 404

    @app.errorhandler(400)
    def bad(e):
        return render_template("error.html", message=str(e.description)), 400

    return app


if __name__ == "__main__":
    create_app(os.environ.get("FDC_DB", "fdc.db")).run(port=int(os.environ.get("PORT", 5001)))
