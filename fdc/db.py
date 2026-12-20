"""SQLite 스키마와 연결."""
from __future__ import annotations

import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('operator','engineer','admin')));
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, key_hash TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chambers (
    id INTEGER PRIMARY KEY, tool TEXT NOT NULL, chamber TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (state IN ('ACTIVE','INHIBITED')),
    inhibited_at TEXT, UNIQUE (tool, chamber));
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY, chamber_id INTEGER NOT NULL REFERENCES chambers(id), version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('CANDIDATE','ACTIVE','ARCHIVED')),
    created_by TEXT NOT NULL, created_at TEXT NOT NULL, activated_by TEXT, activated_at TEXT,
    train_from INTEGER NOT NULL, train_to INTEGER NOT NULL, n_train INTEGER NOT NULL,
    k INTEGER NOT NULL, explained REAL NOT NULL, val_far REAL NOT NULL,
    lim_t2_99 REAL NOT NULL, lim_spe_99 REAL NOT NULL, lim_t2_999 REAL NOT NULL, lim_spe_999 REAL NOT NULL,
    blob BLOB NOT NULL, UNIQUE (chamber_id, version));
CREATE UNIQUE INDEX IF NOT EXISTS ux_active_model ON models(chamber_id) WHERE status = 'ACTIVE';
CREATE TABLE IF NOT EXISTS wafers (
    id INTEGER PRIMARY KEY, wafer_id TEXT UNIQUE NOT NULL, lot_id TEXT NOT NULL,
    chamber_id INTEGER NOT NULL REFERENCES chambers(id), seq INTEGER NOT NULL, since_pm INTEGER NOT NULL,
    received_at TEXT NOT NULL, n_samples INTEGER NOT NULL, trace BLOB NOT NULL, steps BLOB NOT NULL,
    features BLOB NOT NULL, model_id INTEGER REFERENCES models(id), t2 REAL, spe REAL, level INTEGER,
    top_sensors TEXT, label TEXT);
CREATE INDEX IF NOT EXISTS ix_wafer_chamber ON wafers(chamber_id, seq);
CREATE TABLE IF NOT EXISTS alarms (
    id INTEGER PRIMARY KEY, chamber_id INTEGER NOT NULL REFERENCES chambers(id),
    severity TEXT NOT NULL CHECK (severity IN ('WARNING','CRITICAL')), rule TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('OPEN','ACK','CLOSED')),
    first_wafer TEXT NOT NULL, last_wafer TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 1,
    top_sensors TEXT NOT NULL, ocap TEXT NOT NULL, opened_at TEXT NOT NULL,
    ack_by TEXT, ack_at TEXT, ack_note TEXT, closed_by TEXT, closed_at TEXT, cause TEXT, action TEXT);
CREATE INDEX IF NOT EXISTS ix_alarm_open ON alarms(chamber_id, severity, status);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, topic TEXT NOT NULL, payload TEXT NOT NULL, sent_at TEXT);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, username TEXT NOT NULL, action TEXT NOT NULL,
    target TEXT NOT NULL, detail TEXT);
"""


def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False, timeout=15, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


def init(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
