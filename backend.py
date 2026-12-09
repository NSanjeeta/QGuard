"""QGuard backend: the single source of truth for Stage 11 and Stage 12 decisions.

The dashboard only calls these functions and displays their results.

INTEGRATION NOTE: this engine implements the confirmed Stage 11/12 logic from the
project specification. If you want to use your own qguard_stage11_12_integrated.py,
replace `evaluate_observation` / `verify_recovery` / `reintegration_checks` below with
thin wrappers around the functions in that file, keeping the same return shapes.
"""
import json
import random
import importlib
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

import db
from config import (PARAMS, REQUIRED_CONSECUTIVE, TARGET_SENSOR, SENSORS,
                    ORIGINAL_ARCHITECTURE, FEATURES_CSV_CANDIDATES)

SIM = "SIMULATED"


# ---------------------------------------------------------------------------
# Operating-mode management. The backend owns the selected source of truth.
MODE_SCHEMA = """
CREATE TABLE IF NOT EXISTS qguard_system_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_ts TEXT NOT NULL
)
"""


def _ensure_mode_table():
    with db.conn() as c:
        c.execute(MODE_SCHEMA)
        c.execute(
            "INSERT OR IGNORE INTO qguard_system_settings(setting_key,setting_value,updated_ts) VALUES(?,?,?)",
            ("operating_mode", "SIMULATION", db.now()),
        )


def get_operating_mode() -> str:
    _ensure_mode_table()
    with db.conn() as c:
        row = c.execute(
            "SELECT setting_value FROM qguard_system_settings WHERE setting_key='operating_mode'"
        ).fetchone()
    return str(row[0]) if row else "SIMULATION"


def realtime_adapter_status() -> dict:
    """Probe the optional root-level qguard_realtime_adapter integration.

    Adapter contract when hardware is integrated:
      is_connected() -> bool
      read_latest() -> pandas.DataFrame with the same sensor telemetry columns
    No CSV fallback is permitted in REAL_TIME mode.
    """
    try:
        adapter = importlib.import_module("qguard_realtime_adapter")
    except ImportError:
        return {"available": False, "connected": False,
                "message": "REAL-TIME acquisition adapter is not installed."}
    try:
        connected = bool(adapter.is_connected())
        return {"available": True, "connected": connected,
                "message": "Acquisition connected." if connected else "Adapter loaded; no live connection."}
    except Exception as exc:
        return {"available": True, "connected": False,
                "message": f"Acquisition adapter error: {exc}"}


def set_operating_mode(mode: str) -> dict:
    mode = str(mode).strip().upper()
    if mode not in {"SIMULATION", "REAL_TIME"}:
        raise ValueError("Operating mode must be SIMULATION or REAL_TIME.")
    _ensure_mode_table()
    with db.conn() as c:
        c.execute(
            "UPDATE qguard_system_settings SET setting_value=?,updated_ts=? WHERE setting_key='operating_mode'",
            (mode, db.now()),
        )
    status = realtime_adapter_status() if mode == "REAL_TIME" else {
        "available": True, "connected": True, "message": "Using project dataset simulation."
    }
    db.add_event("SYSTEM", 1, "OPERATING_MODE_CHANGED", mode,
                 "SYSTEM", status["message"])
    return status


def _realtime_readings() -> pd.DataFrame:
    status = realtime_adapter_status()
    if not status["connected"]:
        return pd.DataFrame()
    adapter = importlib.import_module("qguard_realtime_adapter")
    data = adapter.read_latest()
    if not isinstance(data, pd.DataFrame):
        raise TypeError("qguard_realtime_adapter.read_latest() must return a pandas DataFrame.")
    return data.copy()


# ----------------------------------------------------------------- Stage 11
def evaluate_observation(obs: dict) -> dict:
    """Compare all four parameters to the recovery limits."""
    res, reasons = {}, []
    for k, p in PARAMS.items():
        v = obs[k]
        ok = p["lower"] <= v <= p["upper"]
        res[k] = ok
        if not ok:
            side = "below lower" if v < p["lower"] else "above upper"
            reasons.append(f"{p['label']} {v:g} {p['unit']} {side} limit "
                           f"[{p['lower']:g}, {p['upper']:g}]")
    return dict(results=res, overall=all(res.values()), reasons=reasons)


def verify_recovery(observations: list, final: bool = True) -> dict:
    """Consecutive-valid logic. A failed observation resets the counter.

    RECOVERED      : current streak >= REQUIRED_CONSECUTIVE
    RECOVERING     : streak is between 1 and REQUIRED-1 and the run is not final
    NOT_RECOVERED  : otherwise
    """
    streak = max_streak = n_pass = 0
    rows = []
    for i, o in enumerate(observations, 1):
        ev = evaluate_observation(o)
        if ev["overall"]:
            streak += 1
            n_pass += 1
        else:
            streak = 0
        max_streak = max(max_streak, streak)
        rows.append(dict(obs_no=i, **ev, streak=streak))
    if streak >= REQUIRED_CONSECUTIVE:
        status = "RECOVERED"
    elif not final and streak > 0:
        status = "RECOVERING"
    else:
        status = "NOT_RECOVERED"
    return dict(status=status, consecutive=streak, max_streak=max_streak,
                n_obs=len(observations), n_pass=n_pass,
                n_fail=len(observations) - n_pass,
                eligible=status == "RECOVERED", rows=rows)


# ------------------------------------------------------------- simulation
def _in_range(rng, key):
    p = PARAMS[key]
    if key == "missed":
        return 0
    half = (p["upper"] - p["lower"]) / 2
    return round(p["median"] + rng.uniform(-0.6, 0.6) * half, 3)


def _out_of_range(rng, key):
    p = PARAMS[key]
    if key == "missed":
        return rng.randint(2, 6)
    span = p["upper"] - p["lower"]
    sign = rng.choice([-1, 1])
    edge = p["upper"] if sign > 0 else p["lower"]
    return round(edge + sign * span * rng.uniform(0.2, 0.6), 3)


def generate_scenario(name: str, seed: int = None):
    """Return (list of observations, flags). SIMULATED data only."""
    rng = random.Random(seed)
    if name == "Successful Recovery":
        pattern = [True] * 7
    elif name == "Failed Recovery":
        pattern = [False] * 7
    elif name == "Intermittent Recovery":
        pattern = ([True] * 3 + [False]) * 3          # 12 obs, 9 pass, 3 fail, max streak 3
    else:
        raise ValueError(name)
    start = datetime.now()
    out = []
    for i, good in enumerate(pattern):
        o = dict(sensor_id=TARGET_SENSOR,
                 ts=(start + timedelta(minutes=i)).isoformat(timespec="seconds"))
        if good:
            for k in PARAMS:
                o[k] = _in_range(rng, k)
        else:
            bad = set(rng.sample(list(PARAMS), rng.randint(2, 4)))
            for k in PARAMS:
                o[k] = _out_of_range(rng, k) if k in bad else _in_range(rng, k)
            if name == "Failed Recovery":              # every observation must fail
                pass
        out.append(o)
    return out


def run_recovery(scenario: str, seed: int = None, source: str = SIM) -> int:
    obs = generate_scenario(scenario, seed)
    v = verify_recovery(obs, final=True)
    with db.conn() as c:
        cur = c.execute(
            "INSERT INTO recovery_runs(ts,sensor_id,scenario,source,status,consecutive,"
            "max_streak,n_obs,n_pass,n_fail,eligible) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (db.now(), TARGET_SENSOR, scenario, source, v["status"], v["consecutive"],
             v["max_streak"], v["n_obs"], v["n_pass"], v["n_fail"], int(v["eligible"])))
        run_id = cur.lastrowid
        for o, r in zip(obs, v["rows"]):
            res = r["results"]
            c.execute(
                "INSERT INTO recovery_obs(run_id,obs_no,sensor_id,ts,rssi,response_ms,packet_rate,"
                "missed,rssi_ok,response_ms_ok,packet_rate_ok,missed_ok,overall_ok,streak,"
                "fail_reasons,source) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, r["obs_no"], o["sensor_id"], o["ts"], o["rssi"], o["response_ms"],
                 o["packet_rate"], o["missed"], int(res["rssi"]), int(res["response_ms"]),
                 int(res["packet_rate"]), int(res["missed"]), int(r["overall"]), r["streak"],
                 "; ".join(r["reasons"]), source))
            c.execute("INSERT INTO events(ts,sensor_id,stage,event_type,status,source,detail) "
                      "VALUES(?,?,?,?,?,?,?)",
                      (o["ts"], o["sensor_id"], 11,
                       "RECOVERY_OBSERVATION_PASSED" if r["overall"] else "RECOVERY_OBSERVATION_FAILED",
                       "PASS" if r["overall"] else "FAIL", source,
                       f"run {run_id} obs {r['obs_no']} streak {r['streak']}"))
    db.add_event(TARGET_SENSOR, 11, "RECOVERY_VERIFICATION_COMPLETED", v["status"], source,
                 f"run {run_id} scenario {scenario}: {v['n_pass']}/{v['n_obs']} passed, "
                 f"max streak {v['max_streak']}")
    return run_id


# ----------------------------------------------------------------- Stage 12
def reintegration_checks(run: dict, obs: pd.DataFrame) -> list:
    last = obs.tail(REQUIRED_CONSECUTIVE)
    checks = [
        ("Stage 11 final status is RECOVERED", run["status"] == "RECOVERED", f"status = {run['status']}"),
        (f"Required consecutive valid observations achieved ({REQUIRED_CONSECUTIVE})",
         run["consecutive"] >= REQUIRED_CONSECUTIVE, f"consecutive = {run['consecutive']}"),
        ("Last required observations all passed",
         len(last) >= REQUIRED_CONSECUTIVE and bool(last["overall_ok"].all()),
         f"{int(last['overall_ok'].sum())}/{len(last)} of last observations passed"),
        ("Observations belong to the target sensor",
         bool((obs["sensor_id"] == TARGET_SENSOR).all()) and run["sensor_id"] == TARGET_SENSOR,
         f"target = {TARGET_SENSOR}"),
        ("Target sensor exists in the original architecture",
         TARGET_SENSOR in ORIGINAL_ARCHITECTURE, f"original = {ORIGINAL_ARCHITECTURE}"),
    ]
    return [dict(check=n, passed=bool(p), detail=d) for n, p, d in checks]


def run_reintegration(run_id: int) -> dict:
    runs = db.runs()
    run = runs[runs.run_id == run_id].iloc[0].to_dict()
    obs = db.run_obs(run_id)
    checks = reintegration_checks(run, obs)
    ok = all(c["passed"] for c in checks)
    failed = [c["check"] for c in checks if not c["passed"]]
    source = run["source"]
    if ok:
        db.set_sensor_status(TARGET_SENSOR, "ACTIVE", f"Reintegrated after recovery run {run_id}", source)
        decision = "REINTEGRATED"
        db.add_event(TARGET_SENSOR, 12, "REINTEGRATION_APPROVED", decision, source, f"run {run_id}")
        db.add_event(TARGET_SENSOR, 12, "ARCHITECTURE_RESTORED", "ACTIVE", source,
                     "Logical architecture restored (no physical reconnection implied)")
    else:
        decision = "REINTEGRATION_BLOCKED"
        db.add_event(TARGET_SENSOR, 12, "REINTEGRATION_BLOCKED", decision, source,
                     "; ".join(failed))
    with db.conn() as c:
        c.execute("INSERT INTO reintegration(ts,run_id,sensor_id,decision,checks_json,failed_checks,"
                  "arch_restored,flag_cleared,history_preserved,source) VALUES(?,?,?,?,?,?,?,?,?,?)",
                  (db.now(), run_id, TARGET_SENSOR, decision, json.dumps(checks),
                   "; ".join(failed), int(ok), int(ok), 1, source))
    return dict(decision=decision, checks=checks, failed=failed)


# ------------------------------------------------- Stage 9: isolation coverage
def run_coverage_compensation(isolated_sensor: str, available_sensors: list, cycle: int) -> dict:
    """Run the QAOA optimizer and return verified coverage geometry for the UI.

    The dashboard calls this backend function; it does not make sensor-selection
    or coverage decisions itself. QAOA results are cached by the optimizer.
    """
    import qguard_qaoa_optimizer as qaoa

    isolated_sensor = str(isolated_sensor).strip().upper()
    cycle = int(cycle)
    qres = qaoa.optimize_for_isolation(
        isolated_sensor=isolated_sensor,
        available_sensors=available_sensors,
        cycles=(cycle,),
    )
    masks, cell_area, _ = qaoa.create_sensor_masks()
    target = masks[(isolated_sensor, qaoa.NORMAL_RADIUS_M)]
    selected_text = qres.get("qaoa_selected_combination", "NONE")
    selected = [] if selected_text == "NONE" else selected_text.split("+")

    covered = np.zeros_like(target, dtype=bool)
    for sensor_id in selected:
        covered |= target & masks[(sensor_id, qaoa.OPTIMIZATION_RADIUS_M)]
    gap = target & ~covered

    # Coordinates come from the same placement grid used by the optimizer.
    grid_x = np.asarray(qaoa.placement.X, dtype=float).ravel()
    grid_y = np.asarray(qaoa.placement.Y, dtype=float).ravel()
    target_area = float(np.count_nonzero(target) * cell_area)
    covered_area = float(np.count_nonzero(covered) * cell_area)
    gap_area = float(np.count_nonzero(gap) * cell_area)

    return {
        "qaoa": qres,
        "profile": pd.DataFrame(qres.get("radius_expansion_profile", [])),
        "selected": selected,
        "target_area_m2": target_area,
        "compensated_area_m2": covered_area,
        "gap_area_m2": gap_area,
        "compensated_percent": 100.0 * covered_area / target_area if target_area else 0.0,
        "gap_percent": 100.0 * gap_area / target_area if target_area else 0.0,
        "gap_x": grid_x[gap],
        "gap_y": grid_y[gap],
        "expanded_radius_m": qaoa.OPTIMIZATION_RADIUS_M,
    }


# ------------------------------------------------- Stages 1-4: dataset access
def load_features():
    """Load qguard_features.csv if present. Returns (df or None, path or None)."""
    for p in FEATURES_CSV_CANDIDATES:
        if p.exists():
            try:
                return pd.read_csv(p), p
            except Exception:
                return None, p
    return None, None


def detect_columns(df: pd.DataFrame):
    low = {c.lower(): c for c in df.columns}
    sensor = next((low[k] for k in ("sensor_id", "sensor", "sensor_name", "node", "node_id") if k in low), None)
    time = next((low[k] for k in ("timestamp", "time", "datetime", "date", "cycle") if k in low), None)
    nums = [c for c in df.select_dtypes("number").columns if c != time]
    return sensor, time, nums


# ------------------------------------------------------- derived system state
def system_state() -> dict:
    arch = db.architecture()
    cnt = arch["status"].value_counts().to_dict()
    runs = db.runs()
    latest = runs.iloc[0].to_dict() if len(runs) else None
    reint = db.reintegrations()
    return dict(
        arch=arch, total=len(arch), active=cnt.get("ACTIVE", 0), isolated=cnt.get("ISOLATED", 0),
        recovering=int(latest is not None and latest["status"] == "RECOVERING"),
        recovered=int((runs["status"] == "RECOVERED").sum()) if len(runs) else 0,
        reintegrated=int((reint["decision"] == "REINTEGRATED").sum()) if len(reint) else 0,
        latest_run=latest,
    )


def explanation(s: dict) -> str:
    iso = s["arch"][s["arch"].status == "ISOLATED"].sensor_id.tolist()
    act = s["arch"][s["arch"].status == "ACTIVE"].sensor_id.tolist()
    txt = f"{s['total']} sensors are registered in the monitoring architecture. "
    if iso:
        txt += (f"{', '.join(iso)} is isolated; {', '.join(act)} remain operational. "
                "Recovery verification and reintegration checks are required before reintegration.")
    else:
        txt += "All sensors are logically ACTIVE (logical restoration only; no physical reconnection is implied)."
    r = s["latest_run"]
    if r:
        txt += (f" Latest recovery run #{r['run_id']} ({r['source']}): {r['status']}, "
                f"{r['n_pass']}/{r['n_obs']} observations passed, current streak {r['consecutive']}/"
                f"{REQUIRED_CONSECUTIVE}.")
    return txt

# ---------------------------------------------------------------------------
# Dashboard-driven demonstration controls. All state changes remain backend-owned.
from pathlib import Path
import sqlite3

DEMO_DATASET = Path(__file__).resolve().parent / "QGuard_dataset.csv"
DEMO_STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS qguard_demo_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    abnormal_sensor TEXT,
    abnormality_active INTEGER NOT NULL DEFAULT 0,
    abnormal_readings TEXT,
    updated_ts TEXT
)
"""


def _ensure_demo_state():
    with db.conn() as c:
        c.execute(DEMO_STATE_SCHEMA)
        c.execute("INSERT OR IGNORE INTO qguard_demo_state(id, abnormality_active) VALUES(1,0)")


def load_project_dataset():
    """Load the project's original sensor dataset, not the engineered feature file."""
    if not DEMO_DATASET.exists():
        return None
    try:
        return pd.read_csv(DEMO_DATASET)
    except Exception:
        return None


def latest_sensor_readings():
    """Latest row per sensor from the selected source; never cross-fallback."""
    if get_operating_mode() == "REAL_TIME":
        try:
            df = _realtime_readings()
        except Exception:
            return pd.DataFrame()
    else:
        df = load_project_dataset()
    if df is None or df.empty or "sensor_id" not in df:
        return pd.DataFrame()
    if "cycle" in df:
        df = df.sort_values("cycle")
    return df.groupby("sensor_id", as_index=False).tail(1).sort_values("sensor_id")


def battery_alert_state(threshold=25.0):
    latest = latest_sensor_readings()
    if latest.empty or "battery_percent" not in latest:
        return {"available": False, "alerts": []}
    alerts = latest[latest.battery_percent <= float(threshold)][["sensor_id", "battery_percent"]]
    return {"available": True, "alerts": alerts.to_dict("records"), "threshold": float(threshold),
            "readings": latest[["sensor_id", "battery_percent"]].to_dict("records")}


def demo_state():
    _ensure_demo_state()
    with db.conn() as c:
        row = c.execute("SELECT * FROM qguard_demo_state WHERE id=1").fetchone()
    payload = dict(row) if row else {}
    if payload.get("abnormal_readings"):
        payload["abnormal_readings"] = json.loads(payload["abnormal_readings"])
    return payload


def trigger_demo_abnormality(sensor_id="S3"):
    """Trigger a dataset-backed abnormality in SIMULATION mode only."""
    if get_operating_mode() != "SIMULATION":
        raise RuntimeError("Dataset demo triggers are disabled in REAL-TIME mode.")
    df = load_project_dataset()
    if df is None:
        raise FileNotFoundError(f"Project dataset not found: {DEMO_DATASET}")
    rows = df[df.sensor_id == sensor_id].copy()
    if rows.empty:
        raise ValueError(f"No dataset rows found for {sensor_id}")
    # Prefer the documented demo evidence (-81 dBm and 5 missed messages)
    # when present; otherwise use the strongest recorded missed-message case.
    preferred = rows[(rows["rssi_dbm"] == -81) & (rows["missed_messages"] == 5)]
    if not preferred.empty:
        row = preferred.sort_values("cycle").iloc[0]
    else:
        row = rows.sort_values(["missed_messages", "rssi_dbm"], ascending=[False, True]).iloc[0]
    readings = {
        "cycle": int(row.get("cycle", -1)),
        "rssi": float(row["rssi_dbm"]),
        "response_ms": float(row["response_time_ms"]),
        "packet_rate": float(row["packet_rate_ppm"]),
        "missed": float(row["missed_messages"]),
        "battery_percent": float(row.get("battery_percent", float("nan"))),
        "timestamp": str(row.get("timestamp", "")),
    }
    # The backend must confirm an actual configured-parameter abnormality
    # before publishing an active abnormality alert.
    evaluation = evaluate_observation({k: readings[k] for k in PARAMS})
    if evaluation["overall"]:
        raise ValueError(
            f"The selected dataset row for {sensor_id} is within all configured "
            "abnormality limits; no abnormality alert was activated."
        )
    _ensure_demo_state()
    with db.conn() as c:
        c.execute("UPDATE qguard_demo_state SET abnormal_sensor=?, abnormality_active=1, abnormal_readings=?, updated_ts=? WHERE id=1",
                  (sensor_id, json.dumps(readings), db.now()))
    db.add_event(sensor_id, 6, "DEMO_ABNORMALITY_TRIGGERED", "ABNORMAL" if not evaluation["overall"] else "WITHIN_LIMITS",
                 SIM, {"cycle": readings["cycle"], "readings": readings, "reasons": evaluation["reasons"]})
    return {"sensor_id": sensor_id, "readings": readings, "evaluation": evaluation}


def isolate_demo_sensor(sensor_id="S3"):
    state = demo_state()
    if not state.get("abnormality_active") or state.get("abnormal_sensor") != sensor_id:
        raise RuntimeError("Trigger and verify an abnormality before isolation.")
    readings = state.get("abnormal_readings") or {}
    if not readings or not all(k in readings for k in PARAMS):
        raise RuntimeError("Stored abnormality readings are incomplete; isolation is blocked.")
    evaluation = evaluate_observation({k: readings[k] for k in PARAMS})
    if evaluation["overall"]:
        raise RuntimeError("Backend evaluation is within limits; isolation is not authorized.")
    arch = db.architecture()
    current = arch[arch.sensor_id == sensor_id]
    if current.empty or current.iloc[0].status != "ISOLATED":
        db.set_sensor_status(sensor_id, "ISOLATED", "Operator initiated logical isolation from dashboard demo", SIM)
        db.add_event(sensor_id, 9, "SENSOR_ISOLATED", "ISOLATED", SIM,
                     "Logical isolation; physical radio/power disconnection is not implied.")
    return db.architecture()


def reset_demo_to_normal():
    """Return the demo to its original logical architecture; keep audit history."""
    arch = db.architecture()
    for sensor_id in SENSORS:
        current = arch[arch.sensor_id == sensor_id]
        if current.empty or current.iloc[0].status != "ACTIVE":
            db.set_sensor_status(sensor_id, "ACTIVE", "Dashboard demo reset to original logical architecture", SIM)
    _ensure_demo_state()
    with db.conn() as c:
        c.execute("UPDATE qguard_demo_state SET abnormal_sensor=NULL, abnormality_active=0, abnormal_readings=NULL, updated_ts=? WHERE id=1",
                  (db.now(),))
    db.add_event("S3", 12, "DEMO_RESET", "NORMAL", SIM,
                 "Demo state reset; audit history retained.")


def run_dashboard_recovery(scenario):
    """Run existing Stage 11 verification and Stage 12 checks in SIMULATION mode."""
    if get_operating_mode() != "SIMULATION":
        raise RuntimeError("Simulated recovery scenarios are disabled in REAL-TIME mode.")
    arch = db.architecture()
    target = arch[arch.sensor_id == TARGET_SENSOR]
    if target.empty or target.iloc[0].status != "ISOLATED":
        raise RuntimeError("S3 must be logically isolated before recovery verification.")
    run_id = run_recovery(scenario, source=SIM)
    runs = db.runs()
    matched = runs[runs["run_id"] == run_id]
    if matched.empty:
        raise RuntimeError(f"Recovery run {run_id} was stored but could not be reloaded.")
    run = matched.iloc[0].to_dict()
    reintegration = None
    if run["status"] == "RECOVERED":
        reintegration = run_reintegration(run_id)
        if reintegration.get("decision") == "REINTEGRATED":
            # Clear the active alert only after backend verification and reintegration approval.
            # Recovery observations and the event audit remain stored.
            _ensure_demo_state()
            with db.conn() as c:
                c.execute(
                    "UPDATE qguard_demo_state SET abnormality_active=0, abnormal_readings=NULL, updated_ts=? WHERE id=1",
                    (db.now(),),
                )
    final_runs = db.runs()
    final_match = final_runs[final_runs["run_id"] == run_id]
    if final_match.empty:
        raise RuntimeError(f"Recovery run {run_id} disappeared after reintegration processing.")
    return {"run_id": run_id, "run": final_match.iloc[0].to_dict(), "reintegration": reintegration}


def initialize_dashboard_demo():
    """On first dashboard launch, start the interactive demo in normal state.

    Existing database history is retained. This only initializes the new demo
    control row once; later launches preserve the current architecture state.
    """
    with db.conn() as c:
        c.execute(DEMO_STATE_SCHEMA)
        row = c.execute("SELECT id FROM qguard_demo_state WHERE id=1").fetchone()
        if row is None:
            c.execute("INSERT INTO qguard_demo_state(id, abnormality_active, updated_ts) VALUES(1,0,?)", (db.now(),))
            first_launch = True
        else:
            first_launch = False
    if first_launch:
        arch = db.architecture()
        for sensor_id in SENSORS:
            current = arch[arch.sensor_id == sensor_id]
            if current.empty or current.iloc[0].status != "ACTIVE":
                db.set_sensor_status(sensor_id, "ACTIVE", "Initial dashboard demo state", SIM)
