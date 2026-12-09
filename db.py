"""SQLite persistence. Records are append-only; nothing is deleted after recovery."""
import json
import sqlite3
from datetime import datetime
from contextlib import contextmanager

import pandas as pd

from pathlib import Path

# Keep the database in the project root. This avoids requiring DB_PATH in
# config.py and prevents the dashboard from creating a second database.
BASE_DIR = Path(__file__).resolve().parent
try:
    import config as _config
    SENSORS = getattr(_config, "SENSORS", ["S1", "S2", "S3", "S4", "S5"])
    DB_PATH = Path(getattr(_config, "DB_PATH", BASE_DIR / "qguard.db"))
except Exception:
    SENSORS = ["S1", "S2", "S3", "S4", "S5"]
    DB_PATH = BASE_DIR / "qguard.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  event_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, sensor_id TEXT, stage INTEGER,
  event_type TEXT, status TEXT, source TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS architecture(
  sensor_id TEXT PRIMARY KEY, status TEXT, isolation_flag INTEGER, updated_ts TEXT);
CREATE TABLE IF NOT EXISTS arch_history(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, sensor_id TEXT, old_status TEXT,
  new_status TEXT, reason TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS recovery_runs(
  run_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, sensor_id TEXT, scenario TEXT,
  source TEXT, status TEXT, consecutive INTEGER, max_streak INTEGER, n_obs INTEGER,
  n_pass INTEGER, n_fail INTEGER, eligible INTEGER);
CREATE TABLE IF NOT EXISTS recovery_obs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, obs_no INTEGER, sensor_id TEXT,
  ts TEXT, rssi REAL, response_ms REAL, packet_rate REAL, missed REAL,
  rssi_ok INTEGER, response_ms_ok INTEGER, packet_rate_ok INTEGER, missed_ok INTEGER,
  overall_ok INTEGER, streak INTEGER, fail_reasons TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS reintegration(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, run_id INTEGER, sensor_id TEXT,
  decision TEXT, checks_json TEXT, failed_checks TEXT, arch_restored INTEGER,
  flag_cleared INTEGER, history_preserved INTEGER, source TEXT);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init():
    with conn() as c:
        c.executescript(SCHEMA)
        if c.execute("SELECT COUNT(*) FROM architecture").fetchone()[0] == 0:
            seed_architecture(c)


def seed_architecture(c, reason="Initial project scenario (seed): S3 isolated"):
    """Seeds the documented project scenario. Not a detection result."""
    t = now()
    for s in SENSORS:
        status = "ISOLATED" if s == "S3" else "ACTIVE"
        c.execute("INSERT OR REPLACE INTO architecture VALUES(?,?,?,?)",
                  (s, status, int(status == "ISOLATED"), t))
        c.execute("INSERT INTO arch_history(ts,sensor_id,old_status,new_status,reason,source) "
                  "VALUES(?,?,?,?,?,?)", (t, s, None, status, reason, "PROJECT_SCENARIO"))
    c.execute("INSERT INTO events(ts,sensor_id,stage,event_type,status,source,detail) "
              "VALUES(?,?,?,?,?,?,?)",
              (t, "S3", 9, "ARCHITECTURE_SEEDED", "ISOLATED", "PROJECT_SCENARIO", reason))


def add_event(sensor_id, stage, event_type, status, source, detail=""):
    with conn() as c:
        c.execute("INSERT INTO events(ts,sensor_id,stage,event_type,status,source,detail) "
                  "VALUES(?,?,?,?,?,?,?)",
                  (now(), sensor_id, stage, event_type, status, source,
                   detail if isinstance(detail, str) else json.dumps(detail)))


def set_sensor_status(sensor_id, new_status, reason, source):
    with conn() as c:
        old = c.execute("SELECT status FROM architecture WHERE sensor_id=?", (sensor_id,)).fetchone()
        old = old["status"] if old else None
        t = now()
        c.execute("INSERT OR REPLACE INTO architecture VALUES(?,?,?,?)",
                  (sensor_id, new_status, int(new_status == "ISOLATED"), t))
        c.execute("INSERT INTO arch_history(ts,sensor_id,old_status,new_status,reason,source) "
                  "VALUES(?,?,?,?,?,?)", (t, sensor_id, old, new_status, reason, source))


def reset_architecture_to_scenario():
    """Simulation helper: re-isolates S3. History is kept; a new history row is added."""
    with conn() as c:
        for s in SENSORS:
            status = "ISOLATED" if s == "S3" else "ACTIVE"
            old = c.execute("SELECT status FROM architecture WHERE sensor_id=?", (s,)).fetchone()
            t = now()
            c.execute("INSERT OR REPLACE INTO architecture VALUES(?,?,?,?)",
                      (s, status, int(status == "ISOLATED"), t))
            c.execute("INSERT INTO arch_history(ts,sensor_id,old_status,new_status,reason,source) "
                      "VALUES(?,?,?,?,?,?)",
                      (t, s, old["status"] if old else None, status,
                       "Simulation reset to project scenario", "SIMULATED"))
        c.execute("INSERT INTO events(ts,sensor_id,stage,event_type,status,source,detail) "
                  "VALUES(?,?,?,?,?,?,?)",
                  (now(), "S3", 9, "SIMULATION_ARCHITECTURE_RESET", "ISOLATED", "SIMULATED",
                   "Logical architecture reset for a new simulation. History preserved."))


def q(sql, params=()):
    with conn() as c:
        return pd.read_sql_query(sql, c, params=params)


def architecture():
    return q("SELECT * FROM architecture ORDER BY sensor_id")


def events():
    return q("SELECT * FROM events ORDER BY event_id DESC")


def arch_history():
    return q("SELECT * FROM arch_history ORDER BY id")


def runs():
    return q("SELECT * FROM recovery_runs ORDER BY run_id DESC")


def run_obs(run_id):
    return q("SELECT * FROM recovery_obs WHERE run_id=? ORDER BY obs_no", (int(run_id),))


def all_obs():
    return q("SELECT * FROM recovery_obs ORDER BY id")


def reintegrations():
    return q("SELECT * FROM reintegration ORDER BY id DESC")
