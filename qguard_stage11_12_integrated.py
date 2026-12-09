"""
QGUARD - MODULE 1: STAGE 11 RECOVERY + STAGE 12 REINTEGRATION

ONE FILE / ONE VERIFICATION ENGINE
----------------------------------
- Uses the existing qguard_features.csv to calculate S3's candidate healthy
  communication limits from baseline cycles 1-30.
- Generates three clearly labelled simulated post-recovery scenarios in memory.
- Sends every simulated observation through the SAME verification function.
- Does not create separate simulator or intermediate CSV files.
- Can later accept real S3 observations through verify_observations().

IMPORTANT
---------
1. Confirm cycles 1-30 are genuinely healthy, pre-fault S3 observations.
2. The fault-reference window (151-200) is used only to create fault-like
   SIMULATED readings. It is not treated as post-repair recovery evidence.
3. Recovery limits are prototype, data-derived candidate limits. Validate them
   against device/network specifications and controlled tests.
4. Five consecutive passing observations is a prototype setting, not a
   universal engineering standard.
5. RECOVERED means eligible for a separate reintegration check. This program
   does not reconnect S3 or provide cybersecurity clearance.

Run:
    python qguard_stage11_12_integrated.py

Required packages:
    pandas
    numpy
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

STAGE11_VERSION = "UNIFIED_S3_RECOVERY_V3_STAGE12_REINTEGRATION"

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_CANDIDATES = [
    PROJECT_ROOT / "qguard_features.csv",
    PROJECT_ROOT / "data" / "processed" / "qguard_features.csv",
    Path.cwd() / "qguard_features.csv",
    Path.cwd() / "data" / "processed" / "qguard_features.csv",
]
INPUT_FILE = next(
    (path.resolve() for path in INPUT_CANDIDATES if path.is_file()),
    INPUT_CANDIDATES[0].resolve(),
)

TARGET_SENSOR_ID = "S3"

# Stage 12 logical architecture configuration.
# This represents the original sensor membership and logical operational
# states. It does NOT invent physical wiring/topology that is not present
# in the supplied dataset or upstream project configuration.
INITIAL_SENSOR_IDS = ["S1", "S2", "S3", "S4", "S5"]

# These are assumptions to verify against the upstream project.
BASELINE_START_CYCLE = 1
BASELINE_END_CYCLE = 30

# The synthetic observation cycles start after the baseline window.
# In real-time operation, use the actual isolation/recovery event metadata.
RECOVERY_START_CYCLE = 31

REQUIRED_CONSECUTIVE_VALID = 5
ROBUST_DEVIATION_MULTIPLIER = 3.0
MIN_BASELINE_OBSERVATIONS = 10

DEFAULT_RANDOM_SEED = 42
SIMULATED_OBSERVATION_INTERVAL_SECONDS = 10

COMMUNICATION_CHECKS = {
    "rssi_dbm": "minimum",
    "response_time_ms": "maximum",
    "packet_rate_ppm": "minimum",
    "missed_messages": "maximum",
}

BASELINE_REQUIRED_COLUMNS = [
    "cycle",
    "sensor_id",
    "rssi_dbm",
    "response_time_ms",
    "packet_rate_ppm",
    "missed_messages",
]

OBSERVATION_REQUIRED_COLUMNS = [
    "cycle",
    "sensor_id",
    "rssi_dbm",
    "response_time_ms",
    "packet_rate_ppm",
    "missed_messages",
    "cycle_gap",
]


# ============================================================
# 2. LOAD AND VALIDATE THE EXISTING FEATURE DATASET
# ============================================================

def load_feature_data(feature_file=INPUT_FILE):
    """Load existing QGuard features without modifying the source file."""
    feature_file = Path(feature_file)

    if not feature_file.is_file():
        checked = "\n".join(f"  - {p}" for p in INPUT_CANDIDATES)
        raise FileNotFoundError(
            "qguard_features.csv was not found. Checked:\n" + checked
        )

    df = pd.read_csv(feature_file)

    missing = [
        column for column in BASELINE_REQUIRED_COLUMNS
        if column not in df.columns
    ]
    if missing:
        raise ValueError(f"Feature dataset is missing required columns: {missing}")

    df["sensor_id"] = df["sensor_id"].astype("string").str.strip()

    for column in ["cycle", *COMMUNICATION_CHECKS.keys()]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df["sensor_id"].isna().any():
        raise ValueError("Missing sensor_id values found in feature dataset.")

    if df.duplicated(["sensor_id", "cycle"]).any():
        raise ValueError("Duplicate sensor_id/cycle records found.")

    if TARGET_SENSOR_ID not in set(df["sensor_id"].dropna()):
        raise ValueError(f"{TARGET_SENSOR_ID} is not present in the feature dataset.")

    return df.sort_values(
        ["sensor_id", "cycle"], kind="stable"
    ).reset_index(drop=True)


# ============================================================
# 3. BUILD S3'S CANDIDATE HEALTHY BASELINE
# ============================================================

def robust_scale(values):
    """Calculate a robust spread estimate, with safe fallbacks."""
    values = pd.to_numeric(values, errors="coerce").dropna()

    if values.empty:
        return np.nan

    median = float(values.median())

    mad_scale = float(1.4826 * (values - median).abs().median())
    if np.isfinite(mad_scale) and mad_scale > 0:
        return mad_scale

    iqr_scale = float(
        (values.quantile(0.75) - values.quantile(0.25)) / 1.349
    )
    if np.isfinite(iqr_scale) and iqr_scale > 0:
        return iqr_scale

    std_scale = float(values.std(ddof=0))
    if np.isfinite(std_scale) and std_scale > 0:
        return std_scale

    # A constant baseline has no observed spread. Keep its observed boundary.
    return 0.0


def build_target_baseline(df):
    """
    Calculate S3 limits from baseline cycles only.

    Directional rules:
      minimum -> reading must be >= lower limit
      maximum -> reading must be <= upper limit
    """
    baseline_rows = df[
        (df["sensor_id"] == TARGET_SENSOR_ID)
        & df["cycle"].between(BASELINE_START_CYCLE, BASELINE_END_CYCLE)
    ].copy()

    if len(baseline_rows) < MIN_BASELINE_OBSERVATIONS:
        raise ValueError(
            f"{TARGET_SENSOR_ID} has only {len(baseline_rows)} baseline rows; "
            f"at least {MIN_BASELINE_OBSERVATIONS} are required."
        )

    baseline = {}
    summary_rows = []

    for metric, direction in COMMUNICATION_CHECKS.items():
        values = pd.to_numeric(
            baseline_rows[metric], errors="coerce"
        ).dropna()

        if len(values) < MIN_BASELINE_OBSERVATIONS:
            raise ValueError(
                f"Baseline metric {metric} has only {len(values)} valid values; "
                f"at least {MIN_BASELINE_OBSERVATIONS} are required."
            )

        median = float(values.median())
        scale = robust_scale(values)
        observed_min = float(values.min())
        observed_max = float(values.max())

        if scale == 0:
            lower_limit = observed_min
            upper_limit = observed_max
            method = "CONSTANT_BASELINE_OBSERVED_BOUNDARY"
        else:
            radius = ROBUST_DEVIATION_MULTIPLIER * scale
            lower_limit = median - radius
            upper_limit = median + radius
            method = "MEDIAN_PLUS_MINUS_3_ROBUST_SCALES"

        baseline[metric] = {
            "direction": direction,
            "median": median,
            "scale": scale,
            "lower_limit": float(lower_limit),
            "upper_limit": float(upper_limit),
            "baseline_min": observed_min,
            "baseline_max": observed_max,
            "count": int(values.count()),
        }

        summary_rows.append({
            "sensor_id": TARGET_SENSOR_ID,
            "metric": metric,
            "check_direction": direction,
            "baseline_count": int(values.count()),
            "baseline_median": median,
            "robust_scale": scale,
            "baseline_min": observed_min,
            "baseline_max": observed_max,
            "lower_recovery_limit": float(lower_limit),
            "upper_recovery_limit": float(upper_limit),
            "limit_method": method,
            "baseline_start_cycle": BASELINE_START_CYCLE,
            "baseline_end_cycle": BASELINE_END_CYCLE,
            "baseline_assumption": "MUST_BE_CONFIRMED_HEALTHY_PRE_FAULT_DATA",
        })

    return baseline, pd.DataFrame(summary_rows)


# ============================================================
# 4. THE ONE COMMUNICATION-RECOVERY VERIFICATION ENGINE
# ============================================================

def evaluate_communication_recovery(row, baseline):
    """
    Evaluate one observation using the same directional checks in every mode.

    An observation passes only if all four metrics pass and cycle_gap == 1.
    """
    failures = []

    for metric, direction in COMMUNICATION_CHECKS.items():
        value = row.get(metric, np.nan)
        limits = baseline[metric]

        if pd.isna(value):
            failures.append(f"{metric}_missing")
            continue

        if direction == "minimum" and value < limits["lower_limit"]:
            failures.append(f"{metric}_below_recovery_limit")

        if direction == "maximum" and value > limits["upper_limit"]:
            failures.append(f"{metric}_above_recovery_limit")

        if (
            metric in ("response_time_ms", "packet_rate_ppm", "missed_messages")
            and value < 0
        ):
            failures.append(f"{metric}_negative_value")

    cycle_gap = row.get("cycle_gap", np.nan)
    if pd.isna(cycle_gap) or cycle_gap != 1:
        failures.append("communication_observation_gap_or_missing_cycle_gap")

    return failures


def process_target_sensor(observations, baseline):
    """
    Apply the consecutive-valid-observation state machine to S3 observations.

    This is shared by simulation mode and future real-time mode.
    """
    sensor_df = observations.copy()
    sensor_df = sensor_df.sort_values("cycle", kind="stable").reset_index(drop=True)

    statuses = []
    reasons = []
    streaks = []
    failed_flags = []
    evidence_passed = []
    reintegration_eligibility = []

    valid_streak = 0

    for _, row in sensor_df.iterrows():
        failures = evaluate_communication_recovery(row, baseline)
        failed = bool(failures)

        if failed:
            valid_streak = 0
            status = "NOT_RECOVERED"
            eligibility = "NOT_ELIGIBLE"
        else:
            valid_streak += 1

            if valid_streak >= REQUIRED_CONSECUTIVE_VALID:
                status = "RECOVERED"
                eligibility = "ELIGIBLE_FOR_SEPARATE_REINTEGRATION_CHECK"
            else:
                status = "RECOVERING"
                eligibility = "NOT_YET_ELIGIBLE"

        statuses.append(status)
        reasons.append("; ".join(failures))
        streaks.append(valid_streak)
        failed_flags.append(int(failed))
        evidence_passed.append(not failed)
        reintegration_eligibility.append(eligibility)

    sensor_df["stage11_recovery_check_failed"] = failed_flags
    sensor_df["stage11_recovery_check_failure_reasons"] = reasons
    sensor_df["communication_evidence_passed"] = evidence_passed
    sensor_df["consecutive_valid_observations"] = streaks
    sensor_df["recovery_status"] = statuses
    sensor_df["reintegration_eligibility"] = reintegration_eligibility
    sensor_df["recovery_target"] = True

    return sensor_df


def verify_observations(observations, baseline):
    """
    Public entry point for the verification engine.

    In future real-time mode, pass the collected S3 observation DataFrame here.
    Required columns are listed in OBSERVATION_REQUIRED_COLUMNS.
    """
    missing = [
        column for column in OBSERVATION_REQUIRED_COLUMNS
        if column not in observations.columns
    ]
    if missing:
        raise ValueError(f"Recovery observations are missing columns: {missing}")

    data = observations.copy()
    data["sensor_id"] = data["sensor_id"].astype("string").str.strip()

    if not data["sensor_id"].eq(TARGET_SENSOR_ID).all():
        raise ValueError(
            f"Stage 11 accepts only {TARGET_SENSOR_ID} recovery observations."
        )

    for column in [
        "cycle", "rssi_dbm", "response_time_ms",
        "packet_rate_ppm", "missed_messages", "cycle_gap"
    ]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data["cycle"].isna().any():
        raise ValueError("Recovery observation cycle values must be numeric.")

    if data["cycle"].duplicated().any():
        raise ValueError("Duplicate recovery observation cycle values found.")

    return process_target_sensor(data, baseline)


# ============================================================
# 5. SIMULATION INPUT SOURCE (IN MEMORY, NO EXTRA CSV)
# ============================================================

def sample_passing_observation(baseline, rng):
    """Generate one synthetic, healthy-like observation inside all limits."""
    result = {}

    for metric, direction in COMMUNICATION_CHECKS.items():
        stat = baseline[metric]
        median = stat["median"]
        scale = stat["scale"]
        lower = stat["lower_limit"]
        upper = stat["upper_limit"]

        if metric == "missed_messages":
            # The supplied healthy baseline has zero missed messages.
            # Do not invent packet loss in the successful profile.
            value = max(0, int(round(median)))
        else:
            spread = scale if np.isfinite(scale) and scale > 0 else 0.0
            value = (
                float(rng.normal(median, spread * 0.20))
                if spread > 0 else float(median)
            )
            value = min(max(value, lower), upper)
            if metric in ("response_time_ms", "packet_rate_ppm"):
                value = max(0.0, value)

        result[metric] = value

    return result


def sample_fault_observation(baseline, rng):
    """Generate a correlated, synthetic degraded-communication observation.

    Values are deliberately placed beyond the same baseline-derived limits
    used by the verifier. Offsets are prototype simulation assumptions, not
    calibrated physical sensor/network models.
    """
    severity = float(rng.uniform(0.85, 1.15))

    # Use observed baseline spread where available; otherwise use explicit
    # unit-specific fallback offsets so a constant baseline still yields a
    # meaningful test outside its zero-width limit.
    rssi_scale = baseline["rssi_dbm"]["scale"]
    response_scale = baseline["response_time_ms"]["scale"]
    packet_scale = baseline["packet_rate_ppm"]["scale"]

    rssi_margin = max(2.0, 0.75 * rssi_scale if np.isfinite(rssi_scale) else 0.0)
    response_margin = max(15.0, 0.75 * response_scale if np.isfinite(response_scale) else 0.0)
    packet_margin = max(0.50, 0.75 * packet_scale if np.isfinite(packet_scale) else 0.0)

    # A shared severity factor makes degradation move coherently rather than
    # generating four unrelated random values.
    rssi = baseline["rssi_dbm"]["lower_limit"] - rssi_margin * severity
    response = baseline["response_time_ms"]["upper_limit"] + response_margin * severity
    packet_rate = max(
        0.0,
        baseline["packet_rate_ppm"]["lower_limit"] - packet_margin * severity,
    )
    missed_messages = max(1, int(np.ceil(severity)))

    # Small bounded jitter preserves the intended failing direction.
    result = {
        "rssi_dbm": float(rssi + rng.normal(0.0, 0.10)),
        "response_time_ms": float(response + abs(rng.normal(0.0, 0.50))),
        "packet_rate_ppm": float(max(0.0, packet_rate - abs(rng.normal(0.0, 0.01)))),
        "missed_messages": int(missed_messages),
    }
    return result


def get_scenario_patterns():
    """Define the temporal pass/fail sequence for each interactive scenario."""
    required = REQUIRED_CONSECUTIVE_VALID
    return {
        "1": ("successful_recovery", ["pass"] * (required + 2)),
        "2": ("failed_recovery", ["fail"] * (required + 2)),
        "3": ("intermittent_recovery", [
            "pass", "pass", "pass", "fail",
            "pass", "pass", "pass", "fail",
            "pass", "pass", "pass", "fail",
        ]),
    }


def run_selected_scenario(choice, feature_file=INPUT_FILE, random_seed=DEFAULT_RANDOM_SEED):
    """Generate and verify only the scenario selected by the evaluator."""
    scenarios = get_scenario_patterns()
    if choice not in scenarios:
        raise ValueError("Invalid scenario choice. Enter 1, 2, or 3.")

    scenario_id, pattern = scenarios[choice]
    rng = np.random.default_rng(random_seed)

    feature_data = load_feature_data(feature_file)
    baseline, baseline_summary = build_target_baseline(feature_data)

    raw_rows = []
    for index, planned_state in enumerate(pattern, start=1):
        values = (
            sample_passing_observation(baseline, rng)
            if planned_state == "pass"
            else sample_fault_observation(baseline, rng)
        )
        raw_rows.append({
            "data_origin": "SIMULATED_NOT_SENSOR_MEASURED",
            "sensor_id": TARGET_SENSOR_ID,
            "scenario_id": scenario_id,
            "observation_index": index,
            "elapsed_time_seconds": index * SIMULATED_OBSERVATION_INTERVAL_SECONDS,
            "cycle": RECOVERY_START_CYCLE + index - 1,
            "cycle_gap": 1,
            **values,
        })

    raw_scenario = pd.DataFrame(raw_rows)

    # Every selected scenario uses the same recovery verification engine.
    verified = verify_observations(raw_scenario, baseline)
    final = verified.iloc[-1]
    summary = pd.DataFrame([{
        "sensor_id": TARGET_SENSOR_ID,
        "scenario_id": scenario_id,
        "data_origin": "SIMULATED_NOT_SENSOR_MEASURED",
        "observations_generated": len(verified),
        "passing_observations": int(verified["communication_evidence_passed"].sum()),
        "failing_observations": int(verified["stage11_recovery_check_failed"].sum()),
        "maximum_consecutive_valid_observations": int(verified["consecutive_valid_observations"].max()),
        "required_consecutive_valid_observations": REQUIRED_CONSECUTIVE_VALID,
        "final_recovery_status": final["recovery_status"],
        "final_reintegration_eligibility": final["reintegration_eligibility"],
    }])

    return verified, summary, baseline_summary



# ============================================================
# 6. STAGE 12 - REINTEGRATION AND LOGICAL ARCHITECTURE RESTORATION
# ============================================================

def create_isolated_architecture():
    """
    Build the logical architecture state immediately before Stage 12.

    S3 is isolated; the other sensors remain operational. This is a logical
    simulation of the state already established by the upstream isolation
    stage. It does not physically disconnect or reconnect hardware.
    """
    return {
        sensor_id: {
            "sensor_id": sensor_id,
            "operational_status": (
                "ISOLATED" if sensor_id == TARGET_SENSOR_ID else "ACTIVE"
            ),
            "isolation_flag": sensor_id == TARGET_SENSOR_ID,
        }
        for sensor_id in INITIAL_SENSOR_IDS
    }


def evaluate_reintegration_checks(stage11_observations):
    """
    Stage 12 gate checks.

    Reintegration is allowed only when:
      1. Stage 11's final status is RECOVERED.
      2. The final consecutive-valid streak is at least the required count.
      3. The last required number of observations all passed.
      4. All observations belong to the target sensor.
      5. The target sensor exists in the original logical architecture.

    The checks are operational checks only, not cybersecurity clearance.
    """
    checks = []

    if stage11_observations is None or stage11_observations.empty:
        return pd.DataFrame([{
            "check": "stage11_observations_available",
            "passed": False,
            "details": "No Stage 11 observations were supplied.",
        }])

    latest = stage11_observations.iloc[-1]

    checks.append({
        "check": "stage11_final_status_recovered",
        "passed": latest["recovery_status"] == "RECOVERED",
        "details": f"Final Stage 11 status: {latest['recovery_status']}",
    })

    latest_streak = int(latest["consecutive_valid_observations"])
    checks.append({
        "check": "required_consecutive_valid_observations",
        "passed": latest_streak >= REQUIRED_CONSECUTIVE_VALID,
        "details": (
            f"Latest valid streak: {latest_streak}; "
            f"required: {REQUIRED_CONSECUTIVE_VALID}"
        ),
    })

    last_required = stage11_observations.tail(REQUIRED_CONSECUTIVE_VALID)
    last_window_passed = (
        len(last_required) == REQUIRED_CONSECUTIVE_VALID
        and bool(last_required["communication_evidence_passed"].all())
    )
    checks.append({
        "check": "last_required_observations_all_passed",
        "passed": last_window_passed,
        "details": (
            f"Passing observations in final window: "
            f"{int(last_required['communication_evidence_passed'].sum())}/"
            f"{REQUIRED_CONSECUTIVE_VALID}"
        ),
    })

    target_only = bool(
        stage11_observations["sensor_id"].astype(str).eq(TARGET_SENSOR_ID).all()
    )
    checks.append({
        "check": "observations_belong_to_target_sensor",
        "passed": target_only,
        "details": f"Expected recovery target: {TARGET_SENSOR_ID}",
    })

    in_original_architecture = TARGET_SENSOR_ID in INITIAL_SENSOR_IDS
    checks.append({
        "check": "target_exists_in_original_architecture",
        "passed": in_original_architecture,
        "details": (
            f"Original sensor membership: {', '.join(INITIAL_SENSOR_IDS)}"
        ),
    })

    return pd.DataFrame(checks)


def restore_original_logical_architecture(isolated_architecture, stage11_observations):
    """
    Restore S3 to ACTIVE only if every Stage 12 reintegration check passes.

    Historical records are not deleted. The returned event records the
    logical state change. Physical reconnection requires a real hardware
    control interface and is deliberately not claimed here.
    """
    checks = evaluate_reintegration_checks(stage11_observations)
    eligible = bool(checks["passed"].all())

    restored_architecture = {
        sensor_id: dict(state)
        for sensor_id, state in isolated_architecture.items()
    }

    event = {
        "sensor_id": TARGET_SENSOR_ID,
        "stage12_status": "REINTEGRATED" if eligible else "REINTEGRATION_BLOCKED",
        "architecture_restored": eligible,
        "isolation_flag_cleared": False,
        "reason": "",
        "historical_records_preserved": True,
        "restoration_scope": "LOGICAL_MONITORING_ARCHITECTURE_ONLY",
    }

    if eligible:
        restored_architecture[TARGET_SENSOR_ID]["operational_status"] = "ACTIVE"
        restored_architecture[TARGET_SENSOR_ID]["isolation_flag"] = False
        event["isolation_flag_cleared"] = True
        event["reason"] = (
            "All Stage 12 reintegration checks passed. "
            "Original logical sensor membership restored."
        )
    else:
        # Do not alter the isolated state if any gate fails.
        restored_architecture[TARGET_SENSOR_ID]["operational_status"] = "ISOLATED"
        restored_architecture[TARGET_SENSOR_ID]["isolation_flag"] = True
        failed_checks = checks.loc[~checks["passed"], "check"].tolist()
        event["reason"] = (
            "Reintegration blocked. Failed checks: " + ", ".join(failed_checks)
        )

    return restored_architecture, checks, pd.DataFrame([event])


def architecture_to_dataframe(architecture, phase):
    rows = []
    for sensor_id in INITIAL_SENSOR_IDS:
        state = architecture[sensor_id]
        rows.append({
            "architecture_phase": phase,
            "sensor_id": sensor_id,
            "operational_status": state["operational_status"],
            "isolation_flag": state["isolation_flag"],
        })
    return pd.DataFrame(rows)


def run_stage12(stage11_observations):
    """
    Execute Stage 12 using the Stage 11 result.

    No menu option can force reintegration. The Stage 11 evidence and Stage 12
    checks alone determine whether the logical architecture is restored.
    """
    isolated_architecture = create_isolated_architecture()
    before = architecture_to_dataframe(
        isolated_architecture, "BEFORE_STAGE12"
    )

    final_architecture, checks, event = restore_original_logical_architecture(
        isolated_architecture, stage11_observations
    )
    after = architecture_to_dataframe(
        final_architecture, "AFTER_STAGE12"
    )

    return before, checks, event, after

# ============================================================
# 6. REPORT
# ============================================================

def main():
    print("\n" + "=" * 78)
    print("QGUARD - STAGE 11: S3 COMMUNICATION RECOVERY VERIFICATION")
    print("=" * 78)
    print(f"Version: {STAGE11_VERSION}")
    print(f"Feature dataset: {INPUT_FILE}")
    print(f"Recovery target: {TARGET_SENSOR_ID}")
    print(f"Required consecutive valid observations: {REQUIRED_CONSECUTIVE_VALID}")
    print("\nSELECT A SIMULATION SCENARIO")
    print("-" * 78)
    print("1. Successful Recovery")
    print("2. Failed Recovery")
    print("3. Intermittent Recovery")

    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        if choice in get_scenario_patterns():
            break
        print("Invalid choice. Please enter 1, 2, or 3.")

    try:
        observations, summary, baseline_summary = run_selected_scenario(choice)

        print("\nCANDIDATE S3 COMMUNICATION LIMITS")
        print("-" * 78)
        print(baseline_summary[[
            "metric", "check_direction", "baseline_median",
            "lower_recovery_limit", "upper_recovery_limit", "limit_method",
        ]].to_string(index=False))

        print("\nSELECTED SCENARIO RESULT")
        print("-" * 78)
        print(summary.to_string(index=False))

        print("\nGENERATED S3 OBSERVATIONS AND VERIFICATION RESULTS")
        print("-" * 78)
        print(observations[[
            "observation_index", "rssi_dbm", "response_time_ms",
            "packet_rate_ppm", "missed_messages",
            "communication_evidence_passed",
            "stage11_recovery_check_failure_reasons",
            "consecutive_valid_observations", "recovery_status",
        ]].to_string(index=False))

        # Stage 12 consumes Stage 11 evidence; it cannot be selected manually.
        architecture_before, reintegration_checks, reintegration_event, architecture_after = (
            run_stage12(observations)
        )

        print("\nSTAGE 12 - LOGICAL ARCHITECTURE BEFORE REINTEGRATION")
        print("-" * 78)
        print(architecture_before.to_string(index=False))

        print("\nSTAGE 12 - REINTEGRATION CHECKS")
        print("-" * 78)
        print(reintegration_checks.to_string(index=False))

        print("\nSTAGE 12 - REINTEGRATION EVENT")
        print("-" * 78)
        print(reintegration_event.to_string(index=False))

        print("\nSTAGE 12 - LOGICAL ARCHITECTURE AFTER REINTEGRATION DECISION")
        print("-" * 78)
        print(architecture_after.to_string(index=False))

        print("\nINTERPRETATION")
        print("-" * 78)
        print("- The menu selects a simulation scenario; it does not set the outcome.")
        print("- All four communication parameters are generated for every observation.")
        print("- All scenarios use the same Stage 11 verification engine and thresholds.")
        print("- A failed observation resets the consecutive-valid counter.")
        print("- Stage 12 runs automatically after Stage 11 and cannot be forced by menu input.")
        print("- S3 is restored to ACTIVE only when every reintegration check passes.")
        print("- If Stage 11 or any Stage 12 check fails, S3 remains ISOLATED.")
        print("- Original sensor membership is restored logically; physical reconnection")
        print("  requires a real hardware control interface and is not simulated here.")
        print("- Fault, isolation, and recovery history are preserved.")
        print("- Simulation readings are synthetic, not physical sensor measurements.")
        print("- Operational reintegration is not cybersecurity clearance.")
        print("\nStage 11 and Stage 12 simulation completed.")

    except (FileNotFoundError, ValueError) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
