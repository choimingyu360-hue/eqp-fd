"""FDC 서비스 계층: 수집 → 특징 추출 → 모델 점수 → 알람/인터락 → MES 이벤트(아웃박스).

한 웨이퍼의 처리(저장, 점수, 알람, 챔버 상태 변경, MES 이벤트 기록)는 하나의 트랜잭션이다.
MES로 보낼 이벤트를 바로 전송하지 않고 같은 트랜잭션 안에서 outbox 테이블에 쓰는 이유:
  DB에는 인터락이 저장됐는데 전송이 실패하거나, 전송은 됐는데 DB 커밋이 실패하면 두 시스템의
  상태가 어긋난다. outbox에 함께 커밋하고, 별도 전송기가 outbox를 읽어 보내고 sent_at을 채우면
  '저장되면 반드시 언젠가 전송된다'가 보장된다(트랜잭셔널 아웃박스 패턴).
"""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
import uuid
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np

from . import db
from .features import FEATURES, extract
from .model import PCAModel
from .sim import SENSORS

MAX_SAMPLES = 2000
OCAP = {   # 원인 센서별 1차 조치 (Out-of-Control Action Plan)
    "VALVE_POS": "진공 누설 점검: 헬륨 리크 테스트, 도어·뷰포트 O-ring 확인",
    "FORELINE": "배기 계통 점검: 드라이 펌프 상태, 포어라인 막힘 확인",
    "PRESSURE": "압력 게이지(바라트론) 영점과 제어 밸브 응답 확인",
    "RF_FWD": "아킹 흔적 점검: 챔버 오픈 후 전극·벽면 육안 검사, 아킹 카운터 확인",
    "RF_REFL": "RF 매처 점검: 정합 위치 로그 확인, 매처 커패시터 교체 검토",
    "DC_BIAS": "챔버 시즈닝 상태와 RF 정합 확인, 직전 PM 이력 검토",
    "CF4_FLOW": "MFC 교정: 유량 검증(ROR 테스트), 가스 라인 압력 확인",
    "ESC_TEMP": "칠러 온도·유량 확인, 정전척 온도 센서 교차 검증",
    "STEP_TIME": "종말점 검출(EPD) 신호와 레시피 타임아웃 설정 확인",
}


class ValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class PermissionDenied(PermissionError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def pack(a: np.ndarray, dtype=np.float32) -> bytes:
    return zlib.compress(np.ascontiguousarray(a, dtype=dtype).tobytes(), 3)


def unpack(b: bytes, shape: tuple | None = None, dtype=np.float32) -> np.ndarray:
    a = np.frombuffer(zlib.decompress(b), dtype=dtype)
    return a.reshape(shape) if shape else a


ROLE_LEVEL = {"operator": 1, "engineer": 2, "admin": 3}


class FDCService:
    def __init__(self, path: str, clock=None):
        self.path = path
        self.now = clock or now_iso          # 데모·테스트에서 시뮬레이션 시각을 넣을 수 있게
        self._local = threading.local()
        self._model_cache: dict[int, PCAModel] = {}
        db.init(self.con)

    # ---------------------------------------------------------------- 연결과 트랜잭션
    @property
    def con(self):
        c = getattr(self._local, "con", None)
        if c is None:
            c = self._local.con = db.connect(self.path)
        return c

    @contextmanager
    def tx(self):
        """쓰기 잠금을 처음부터 잡는 트랜잭션. 조회 후 갱신 사이에 다른 쓰기가 끼어들지 못한다."""
        c = self.con
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def q(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.con.execute(sql, args)]

    def audit(self, c, user: str, action: str, target: str, detail: dict | None = None):
        c.execute("INSERT INTO audit(at,username,action,target,detail) VALUES (?,?,?,?,?)",
                  (self.now(), user, action, target, json.dumps(detail, ensure_ascii=False) if detail else None))

    @staticmethod
    def require(role: str, need: str):
        if ROLE_LEVEL.get(role, 0) < ROLE_LEVEL[need]:
            raise PermissionDenied(f"{need} 이상 권한 필요 (현재 {role})")

    # ---------------------------------------------------------------- 사용자·API 키
    def create_user(self, username: str, password: str, role: str):
        from werkzeug.security import generate_password_hash
        with self.tx() as c:
            c.execute("INSERT INTO users(username,pw_hash,role) VALUES (?,?,?)",
                      (username, generate_password_hash(password), role))

    def check_login(self, username: str, password: str) -> dict | None:
        from werkzeug.security import check_password_hash
        row = self.q("SELECT * FROM users WHERE username=?", username)
        if row and check_password_hash(row[0]["pw_hash"], password):
            return {"username": username, "role": row[0]["role"]}
        return None

    def create_api_key(self, name: str) -> str:
        key = "fdc_" + secrets.token_urlsafe(24)
        with self.tx() as c:
            c.execute("INSERT INTO api_keys(name,key_hash,created_at) VALUES (?,?,?)",
                      (name, hash_key(key), self.now()))
        return key

    def check_api_key(self, key: str | None) -> bool:
        return bool(key) and bool(self.q("SELECT 1 FROM api_keys WHERE key_hash=?", hash_key(key)))

    # ---------------------------------------------------------------- 수집
    @staticmethod
    def validate(p: dict) -> tuple[np.ndarray, np.ndarray]:
        errs = []
        for k in ("wafer_id", "lot_id", "tool", "chamber", "seq", "since_pm", "samples", "step_index"):
            if k not in p:
                errs.append(f"{k} 누락")
        if errs:
            raise ValidationError(errs)
        if not isinstance(p["samples"], dict) or set(p["samples"]) != set(SENSORS):
            raise ValidationError([f"samples에는 센서 {len(SENSORS)}개가 모두 있어야 함: {SENSORS}"])
        try:
            trace = np.array([p["samples"][s] for s in SENSORS], dtype=float).T
            steps = np.array(p["step_index"], dtype=int)
        except (TypeError, ValueError):
            raise ValidationError(["센서 값과 step_index는 숫자 배열이어야 함"])
        if trace.ndim != 2 or len(steps) != trace.shape[0]:
            errs.append("센서별 샘플 수와 step_index 길이가 같아야 함")
        elif not 10 <= trace.shape[0] <= MAX_SAMPLES:
            errs.append(f"샘플 수는 10~{MAX_SAMPLES}개")
        elif not np.isfinite(trace).all():
            errs.append("NaN 또는 무한대 값 포함")
        elif set(np.unique(steps)) != {0, 1, 2} or np.any(np.diff(steps) < 0):
            errs.append("step_index는 0,1,2가 모두 있고 감소하지 않아야 함")
        for k in ("seq", "since_pm"):
            if not isinstance(p[k], int) or p[k] < 0:
                errs.append(f"{k}는 0 이상 정수")
        if errs:
            raise ValidationError(errs)
        return trace, steps

    def _chamber(self, c, tool: str, chamber: str) -> dict:
        c.execute("INSERT OR IGNORE INTO chambers(tool,chamber) VALUES (?,?)", (tool, chamber))
        return dict(c.execute("SELECT * FROM chambers WHERE tool=? AND chamber=?", (tool, chamber)).fetchone())

    def _active_model(self, c, chamber_id: int) -> tuple[dict, PCAModel] | tuple[None, None]:
        row = c.execute("SELECT * FROM models WHERE chamber_id=? AND status='ACTIVE'", (chamber_id,)).fetchone()
        if row is None:
            return None, None
        m = self._model_cache.get(row["id"])
        if m is None:
            m = self._model_cache[row["id"]] = PCAModel.from_bytes(row["blob"])
        return dict(row), m

    def ingest(self, p: dict) -> dict:
        trace, steps = self.validate(p)
        feats = extract(trace, steps)
        with self.tx() as c:
            if c.execute("SELECT 1 FROM wafers WHERE wafer_id=?", (p["wafer_id"],)).fetchone():
                return {"status": "duplicate", "wafer_id": p["wafer_id"]}
            ch = self._chamber(c, p["tool"], p["chamber"])
            mrow, model = self._active_model(c, ch["id"])
            res = {"status": "stored", "wafer_id": p["wafer_id"], "chamber_state": ch["state"],
                   "level": None, "alarm": None}
            t2 = spe = level = None
            top = None
            if model is not None:
                sc = model.score(feats, [p["since_pm"]])
                t2, spe = float(sc["t2"][0]), float(sc["spe"][0])
                level = int(model.alarm_level(sc["t2"], sc["spe"])[0])
                l99 = model.lim[0.99]
                contrib = model.sensor_contrib(sc["c_t2"][0], sc["c_spe"][0], t2 / l99["t2"], spe / l99["spe"])
                top = [[k, round(v, 3)] for k, v in list(contrib.items())[:3]]
                res.update(level=level, t2=round(t2, 2), spe=round(spe, 2),
                           t2_ratio=round(t2 / l99["t2"], 3), spe_ratio=round(spe / l99["spe"], 3),
                           top_sensors=top)
            c.execute("""INSERT INTO wafers(wafer_id,lot_id,chamber_id,seq,since_pm,received_at,n_samples,
                         trace,steps,features,model_id,t2,spe,level,top_sensors,label)
                         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (p["wafer_id"], p["lot_id"], ch["id"], p["seq"], p["since_pm"], self.now(), len(steps),
                       pack(trace), pack(steps, np.int8), pack(feats, np.float64),
                       mrow["id"] if mrow else None, t2, spe, level,
                       json.dumps(top) if top else None, p.get("label")))
            if level:
                res["alarm"] = self._alarm_engine(c, ch, p, level, top)
                res["chamber_state"] = c.execute("SELECT state FROM chambers WHERE id=?", (ch["id"],)).fetchone()[0]
            return res

    def _alarm_engine(self, c, ch: dict, p: dict, level: int, top: list) -> dict:
        """경고: 99% 한계 초과. 심각(인터락): 99.9% 초과 1장, 또는 최근 3장 중 2장 경고."""
        recent = [r[0] or 0 for r in c.execute(
            "SELECT level FROM wafers WHERE chamber_id=? ORDER BY seq DESC LIMIT 3", (ch["id"],))]
        critical = level == 2 or sum(1 for v in recent if v >= 1) >= 2
        severity = "CRITICAL" if critical else "WARNING"
        rule = "T2/SPE>99.9%" if level == 2 else ("2 of 3 > 99%" if critical else "T2/SPE>99%")
        ocap = [{"sensor": s, "action": OCAP.get(s, "-")} for s, _ in top[:2]]
        row = c.execute("""SELECT id, count FROM alarms WHERE chamber_id=? AND severity=? AND status!='CLOSED'
                           ORDER BY id DESC LIMIT 1""", (ch["id"], severity)).fetchone()
        if row:          # 같은 챔버·등급의 미종료 알람이 있으면 새로 만들지 않고 합친다
            c.execute("UPDATE alarms SET count=count+1, last_wafer=?, top_sensors=? WHERE id=?",
                      (p["wafer_id"], json.dumps(top), row["id"]))
            alarm_id, new = row["id"], False
        else:
            cur = c.execute("""INSERT INTO alarms(chamber_id,severity,rule,status,first_wafer,last_wafer,
                               top_sensors,ocap,opened_at) VALUES (?,?,?,'OPEN',?,?,?,?,?)""",
                            (ch["id"], severity, rule, p["wafer_id"], p["wafer_id"], json.dumps(top),
                             json.dumps(ocap, ensure_ascii=False), self.now()))
            alarm_id, new = cur.lastrowid, True
        if critical and ch["state"] == "ACTIVE":
            c.execute("UPDATE chambers SET state='INHIBITED', inhibited_at=? WHERE id=?", (self.now(), ch["id"]))
            self._emit(c, "CHAMBER_INHIBIT", {
                "tool": ch["tool"], "chamber": ch["chamber"], "lot_id": p["lot_id"], "wafer_id": p["wafer_id"],
                "alarm_id": alarm_id, "rule": rule, "suspect_sensors": [s for s, _ in top[:2]],
                "request": "HOLD_LOT_AND_INHIBIT_CHAMBER"})
            self.audit(c, "system", "INTERLOCK", f"{ch['tool']}/{ch['chamber']}", {"alarm": alarm_id, "rule": rule})
        return {"id": alarm_id, "severity": severity, "rule": rule, "new": new}

    def _emit(self, c, topic: str, payload: dict):
        payload = {"event_id": "fdc-" + uuid.uuid4().hex[:16], **payload}   # 수신 측 중복 판별용 고유 id
        c.execute("INSERT INTO outbox(created_at,topic,payload) VALUES (?,?,?)",
                  (self.now(), topic, json.dumps(payload, ensure_ascii=False)))

    def dispatch_outbox(self, send) -> int:
        """미전송 이벤트를 순서대로 보내고, 성공한 것만 sent_at을 채운다. 실패하면 거기서 멈춘다(순서 보장)."""
        n = 0
        for row in self.q("SELECT * FROM outbox WHERE sent_at IS NULL ORDER BY id"):
            try:
                send(row["topic"], json.loads(row["payload"]))
            except Exception:
                break
            with self.tx() as c:
                c.execute("UPDATE outbox SET sent_at=? WHERE id=? AND sent_at IS NULL", (self.now(), row["id"]))
            n += 1
        return n

    # ---------------------------------------------------------------- 알람 처리
    def ack_alarm(self, alarm_id: int, user: dict, note: str) -> None:
        self.require(user["role"], "operator")
        with self.tx() as c:
            cur = c.execute("UPDATE alarms SET status='ACK', ack_by=?, ack_at=?, ack_note=? "
                            "WHERE id=? AND status='OPEN'", (user["username"], self.now(), note[:200], alarm_id))
            if cur.rowcount == 0:
                raise ValidationError(["미확인(OPEN) 상태의 알람만 확인할 수 있음"])
            self.audit(c, user["username"], "ALARM_ACK", f"alarm:{alarm_id}", {"note": note[:200]})

    def close_alarm(self, alarm_id: int, user: dict, cause: str, action: str) -> dict:
        self.require(user["role"], "engineer")
        if not cause.strip() or not action.strip():
            raise ValidationError(["종료하려면 원인과 조치를 모두 입력해야 함"])
        with self.tx() as c:
            row = c.execute("SELECT * FROM alarms WHERE id=?", (alarm_id,)).fetchone()
            if row is None or row["status"] == "CLOSED":
                raise ValidationError(["없거나 이미 종료된 알람"])
            c.execute("UPDATE alarms SET status='CLOSED', closed_by=?, closed_at=?, cause=?, action=? WHERE id=?",
                      (user["username"], self.now(), cause[:200], action[:200], alarm_id))
            released = False
            if row["severity"] == "CRITICAL":
                left = c.execute("SELECT COUNT(*) FROM alarms WHERE chamber_id=? AND severity='CRITICAL' "
                                 "AND status!='CLOSED'", (row["chamber_id"],)).fetchone()[0]
                ch = dict(c.execute("SELECT * FROM chambers WHERE id=?", (row["chamber_id"],)).fetchone())
                if left == 0 and ch["state"] == "INHIBITED":
                    c.execute("UPDATE chambers SET state='ACTIVE', inhibited_at=NULL WHERE id=?", (ch["id"],))
                    self._emit(c, "CHAMBER_RELEASE", {"tool": ch["tool"], "chamber": ch["chamber"],
                                                      "alarm_id": alarm_id, "released_by": user["username"]})
                    released = True
            self.audit(c, user["username"], "ALARM_CLOSE", f"alarm:{alarm_id}",
                       {"cause": cause[:200], "action": action[:200], "chamber_released": released})
        return {"released": released}

    # ---------------------------------------------------------------- 모델 관리
    def train_model(self, chamber_id: int, seq_from: int, seq_to: int, user: dict) -> dict:
        """후보 모델 생성. 경고 이상 웨이퍼는 학습에서 빼고, 5장마다 1장은 검증용으로 남겨 오경보율을 잰다."""
        self.require(user["role"], "engineer")
        rows = self.q("SELECT seq, since_pm, features, level FROM wafers WHERE chamber_id=? AND seq BETWEEN ? AND ? "
                      "ORDER BY seq", chamber_id, seq_from, seq_to)
        rows = [r for r in rows if not r["level"]]
        if len(rows) < 150:
            raise ValidationError([f"정상 웨이퍼가 150장 이상 필요 (현재 {len(rows)}장)"])
        X = np.vstack([unpack(r["features"], dtype=np.float64) for r in rows])
        sp = np.array([r["since_pm"] for r in rows])
        val = np.arange(len(rows)) % 5 == 4
        m = PCAModel().fit(X[~val], sp[~val])
        sc = m.score(X[val], sp[val])
        val_far = float((m.alarm_level(sc["t2"], sc["spe"]) > 0).mean())
        full = PCAModel().fit(X, sp)              # 배포용은 전체 데이터로 다시 학습
        with self.tx() as c:
            ver = (c.execute("SELECT MAX(version) FROM models WHERE chamber_id=?", (chamber_id,)).fetchone()[0] or 0) + 1
            cur = c.execute("""INSERT INTO models(chamber_id,version,status,created_by,created_at,train_from,train_to,
                               n_train,k,explained,val_far,lim_t2_99,lim_spe_99,lim_t2_999,lim_spe_999,blob)
                               VALUES (?,?,'CANDIDATE',?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (chamber_id, ver, user["username"], self.now(), seq_from, seq_to, len(rows), full.k,
                             full.explained, val_far, full.lim[0.99]["t2"], full.lim[0.99]["spe"],
                             full.lim[0.999]["t2"], full.lim[0.999]["spe"], full.to_bytes()))
            self.audit(c, user["username"], "MODEL_TRAIN", f"model:{cur.lastrowid}",
                       {"chamber_id": chamber_id, "version": ver, "n": len(rows), "val_far": round(val_far, 4)})
        return {"id": cur.lastrowid, "version": ver, "k": full.k, "val_far": val_far, "n_train": len(rows)}

    def activate_model(self, model_id: int, user: dict) -> None:
        self.require(user["role"], "engineer")
        with self.tx() as c:
            row = c.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
            if row is None or row["status"] != "CANDIDATE":
                raise ValidationError(["후보(CANDIDATE) 상태의 모델만 적용할 수 있음"])
            old = c.execute("SELECT id, version FROM models WHERE chamber_id=? AND status='ACTIVE'",
                            (row["chamber_id"],)).fetchone()
            c.execute("UPDATE models SET status='ARCHIVED' WHERE chamber_id=? AND status='ACTIVE'", (row["chamber_id"],))
            c.execute("UPDATE models SET status='ACTIVE', activated_by=?, activated_at=? WHERE id=?",
                      (user["username"], self.now(), model_id))
            self.audit(c, user["username"], "MODEL_ACTIVATE", f"model:{model_id}",
                       {"chamber_id": row["chamber_id"], "version": row["version"],
                        "replaced": old["version"] if old else None})

    # ---------------------------------------------------------------- 조회 도우미
    def wafer_detail(self, wafer_id: str) -> dict | None:
        rows = self.q("""SELECT w.*, c.tool, c.chamber FROM wafers w JOIN chambers c ON c.id=w.chamber_id
                         WHERE wafer_id=?""", wafer_id)
        if not rows:
            return None
        w = rows[0]
        trace = unpack(w["trace"], (w["n_samples"], len(SENSORS)))
        steps = unpack(w["steps"], dtype=np.int8)
        out = {k: v for k, v in w.items() if k not in ("trace", "steps", "features")}
        out["trace"], out["step_index"] = trace, steps
        out["features"] = dict(zip(FEATURES, unpack(w["features"], dtype=np.float64).tolist()))
        out["top_sensors"] = json.loads(w["top_sensors"]) if w["top_sensors"] else []
        if w["model_id"]:
            m = self._model_cache.get(w["model_id"]) or PCAModel.from_bytes(
                self.q("SELECT blob FROM models WHERE id=?", w["model_id"])[0]["blob"])
            x = unpack(w["features"], dtype=np.float64)
            sc = m.score(x, [w["since_pm"]])
            l99 = m.lim[0.99]
            out["sensor_contrib"] = m.sensor_contrib(sc["c_t2"][0], sc["c_spe"][0],
                                                     sc["t2"][0] / l99["t2"], sc["spe"][0] / l99["spe"])
            out["top_features"] = m.top_features(sc["c_t2"][0], sc["c_spe"][0], 6)
            out["lim"] = m.lim
        return out

    def reference_band(self, chamber_id: int, n: int = 40) -> tuple[np.ndarray, np.ndarray] | None:
        """같은 챔버 최근 정상 웨이퍼들의 메인 단계 평균 트레이스 ± 3σ (화면의 기준 밴드)."""
        rows = self.q("SELECT n_samples, trace FROM wafers WHERE chamber_id=? AND level=0 ORDER BY seq DESC LIMIT ?",
                      chamber_id, n)
        if len(rows) < 10:
            return None
        L = min(r["n_samples"] for r in rows)
        arr = np.stack([unpack(r["trace"], (r["n_samples"], len(SENSORS)))[:L] for r in rows])
        return arr.mean(axis=0), arr.std(axis=0)
