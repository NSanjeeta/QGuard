"""QGUARD root configuration.

Keep this file in the QuantumGuard project root beside app.py, backend.py and db.py.
The limits below are the prototype limits currently used by the recovery verifier;
they are not certified physical-network specifications.
"""
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "qguard.db"
DATASET_PATH = BASE_DIR / "QGuard_dataset.csv"
FEATURES_CSV_CANDIDATES = [
    BASE_DIR / "qguard_features.csv",
    BASE_DIR / "data" / "qguard_features.csv",
    BASE_DIR.parent / "qguard_features.csv",
]

# Sensor architecture
SENSORS = ["S1", "S2", "S3", "S4", "S5"]
ORIGINAL_ARCHITECTURE = list(SENSORS)
TARGET_SENSOR = "S3"

# Recovery verification
REQUIRED_CONSECUTIVE = 5
BASELINE_CYCLES = (1, 30)

# key -> label, unit, baseline median, lower limit, upper limit
PARAMS = {
    "rssi": {
        "label": "RSSI", "unit": "dBm", "median": -60.00,
        "lower": -64.447800, "upper": -55.552200,
    },
    "response_ms": {
        "label": "Response Time", "unit": "ms", "median": 75.26,
        "lower": 41.434481, "upper": 109.085519,
    },
    "packet_rate": {
        "label": "Packet Rate", "unit": "packets/min", "median": 5.92,
        "lower": 5.074918, "upper": 6.765082,
    },
    "missed": {
        "label": "Missed Messages", "unit": "count", "median": 0,
        "lower": 0, "upper": 0,
    },
}

# Dashboard colour palette
C = {
    "cyan": "#22d3ee", "green": "#22c55e", "amber": "#fbbf24",
    "orange": "#fb923c", "red": "#ef4444", "purple": "#a78bfa",
    "grey": "#6b7280", "bg": "#070b14", "panel": "#0e1524",
    "border": "#1e2a44", "text": "#e5ecff", "muted": "#8b97b5",
}

# Internal engineering stages (not intended as dashboard navigation)
STAGES = [
    (1, "Data Acquisition"), (2, "Data Validation"),
    (3, "Data Preprocessing"), (4, "Feature Extraction"),
    (5, "Baseline Establishment"), (6, "Abnormality Detection"),
    (7, "Abnormality Analysis"), (8, "Abnormality Classification"),
    (9, "Sensor Isolation"), (10, "Isolation Monitoring"),
    (11, "Recovery Verification"),
    (12, "Reintegration & Architecture Restoration"),
]

STAGE_IMPL = {
    1: "AUDIT_PENDING", 2: "AUDIT_PENDING", 3: "SCRIPT_EXISTS",
    4: "DATASET_EXISTS", 5: "PARTIAL", 6: "AUDIT_PENDING",
    7: "AUDIT_PENDING", 8: "AUDIT_PENDING", 9: "AUDIT_PENDING",
    10: "AUDIT_PENDING", 11: "IMPLEMENTED", 12: "IMPLEMENTED",
}
