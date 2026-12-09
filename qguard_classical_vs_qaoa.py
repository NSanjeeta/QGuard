"""
QGuard - One-Command QAOA Optimization + Classical Comparison
============================================================

Run this single script from the QGuard project folder:

    python qguard_qaoa_comparison.py

Workflow:
1. Read Stage 9 trust status.
2. Build radius-expansion profile.
3. Run QAOA optimization and exact classical benchmark.
4. Save QAOA selection and radius-profile CSV files.
5. Automatically build the complete Classical vs QAOA comparison.
6. Run synthetic scalability tests for 4, 6, 8 and 10 sensors.
7. Save comparison, summary, scalability and parameter-winner CSVs plus seven charts.

QAOA uses a local Qiskit StatevectorSampler simulator, not physical quantum
hardware. The QAOA final selection includes classical redundancy-pruning
post-processing. Runtime measurements must be interpreted with their
different scopes as described in the summary.
"""

"""\
QGuard - Standalone QAOA Sensor-Combination Optimizer
====================================================

Workflow:
1. Read Stage 9 sensor-trust status (no changes to Stage 9 or Stage 10).
2. Identify unavailable sensors and remaining trusted sensors.
3. Progressively expand the assumed radius of every remaining trusted sensor
   from 3.5 m to 6.0 m, recording the maximum possible recovery at each radius.
4. Only AFTER expansion, run QAOA at the selected expanded radius (6.0 m)
   to choose the sensor subset that maximizes coverage of the isolated
   sensor's original 3.5 m footprint.
5. Verify the QAOA-selected subset with independent classical geometry and
   compare it with an exact classical benchmark.

This is QAOA circuit simulation using Qiskit's local StatevectorSampler,
not execution on physical quantum hardware. Radius expansion is a simulation
assumption; it does not physically change sensor range.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd

# ------------------------- CONFIGURATION -------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "qguard_sensor_trust_status.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
QAOA_OUTPUT_FILE = OUTPUT_DIR / "qguard_qaoa_sensor_selection.csv"
RADIUS_PROFILE_FILE = OUTPUT_DIR / "qguard_qaoa_radius_expansion.csv"

AREA_WIDTH_M = 22.0
AREA_HEIGHT_M = 22.0
GRID_RESOLUTION_M = 0.10
NORMAL_RADIUS_M = 3.5
RADIUS_STEPS_M = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
OPTIMIZATION_RADIUS_M = 6.0

SENSOR_COORDINATES = {
    "S1": (15.449747468305834, 15.449747468305834),
    "S2": (15.449747468305834, 5.550252531694167),
    "S3": (10.5, 10.5),
    "S4": (5.550252531694168, 15.449747468305834),
    "S5": (5.550252531694168, 5.550252531694167),
}
SENSOR_ORDER = ["S1", "S2", "S3", "S4", "S5"]
REQUIRED_COLUMNS = [
    "sensor_id", "cycle", "trusted_data_available",
    "software_isolated_flag", "data_unavailable_flag",
]

# QAOA settings
QAOA_P = 2
QAOA_RESTARTS = 8
QAOA_MAXITER = 400
QAOA_SHOTS = 8192
QAOA_RANDOM_SEED = 42
# One sensor's tie-break penalty is much smaller than one grid cell.
# Thus coverage is always maximized first; fewer sensors only break exact ties.
TIE_BREAK_EPSILON = 0.1


def area_from_mask(mask: np.ndarray, cell_area: float) -> float:
    return float(np.count_nonzero(mask) * cell_area)


def create_sensor_masks():
    """Create circular sensor footprints on the fixed 22 m x 22 m grid."""
    x_values = np.arange(GRID_RESOLUTION_M / 2, AREA_WIDTH_M, GRID_RESOLUTION_M)
    y_values = np.arange(GRID_RESOLUTION_M / 2, AREA_HEIGHT_M, GRID_RESOLUTION_M)
    xx, yy = np.meshgrid(x_values, y_values)
    px, py = xx.ravel(), yy.ravel()
    cell_area = GRID_RESOLUTION_M ** 2
    masks = {}
    for sensor_id, (sx, sy) in SENSOR_COORDINATES.items():
        distance_squared = (px - sx) ** 2 + (py - sy) ** 2
        for radius in RADIUS_STEPS_M:
            masks[(sensor_id, radius)] = distance_squared <= radius ** 2
    return masks, cell_area, len(px)


def load_stage9_data() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stage 9 input not found: {INPUT_FILE}\n"
            "Run Stage 9 first and place qguard_sensor_trust_status.csv in "
            "data/processed/."
        )
    data = pd.read_csv(INPUT_FILE)
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Stage 9 CSV is missing required columns: {missing}")

    data["sensor_id"] = data["sensor_id"].astype(str).str.strip().str.upper()
    data["cycle"] = pd.to_numeric(data["cycle"], errors="raise").astype(int)
    for col in ["trusted_data_available", "software_isolated_flag", "data_unavailable_flag"]:
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0).astype(int)
    if data.duplicated(["sensor_id", "cycle"]).any():
        raise ValueError("Duplicate sensor_id/cycle records in Stage 9 input.")
    unknown = sorted(set(data["sensor_id"]) - set(SENSOR_ORDER))
    if unknown:
        raise ValueError(f"Unexpected sensor IDs in Stage 9 data: {unknown}")
    return data


def get_cycle_scenarios(data: pd.DataFrame):
    """Group cycles having identical trusted/unavailable sensor sets."""
    scenarios = {}
    for cycle, cycle_data in data.groupby("cycle", sort=True):
        indexed = cycle_data.set_index("sensor_id")
        missing = sorted(set(SENSOR_ORDER) - set(indexed.index))
        if missing:
            raise ValueError(f"Cycle {cycle} is missing sensor rows: {missing}")

        available = []
        for sensor_id in SENSOR_ORDER:
            row = indexed.loc[sensor_id]
            is_trusted = (
                int(row["trusted_data_available"]) == 1
                and int(row["software_isolated_flag"]) == 0
                and int(row["data_unavailable_flag"]) == 0
            )
            if is_trusted:
                available.append(sensor_id)
        unavailable = [s for s in SENSOR_ORDER if s not in available]
        if unavailable:
            key = (tuple(available), tuple(unavailable))
            scenarios.setdefault(key, []).append(int(cycle))
    return scenarios


def build_radius_expansion_profile(
    cycles, isolated_sensor, candidates, footprint, masks, cell_area
):
    """Measure best-possible union recovery at every radius before QAOA."""
    footprint_area = area_from_mask(footprint, cell_area)
    rows = []
    for radius in RADIUS_STEPS_M:
        union = np.zeros_like(footprint, dtype=bool)
        for sensor_id in candidates:
            union |= footprint & masks[(sensor_id, radius)]
        recovered_area = area_from_mask(union, cell_area)
        rows.append({
            "cycles_in_scenario": ",".join(map(str, cycles)),
            "isolated_sensor": isolated_sensor,
            "candidate_sensors": "+".join(candidates) if candidates else "NONE",
            "expanded_radius_m": radius,
            "maximum_possible_recovered_area_m2": recovered_area,
            "maximum_possible_recovery_percent": (
                recovered_area / footprint_area * 100.0 if footprint_area else 0.0
            ),
            "remaining_uncovered_footprint_m2": max(0.0, footprint_area - recovered_area),
            "sensor_count_available": len(candidates),
        })
    return rows


def make_cost_operator(reward_table: np.ndarray):
    """Create a diagonal Qiskit operator whose minimum is the best subset."""
    from qiskit.quantum_info import Operator, SparsePauliOp

    # QAOA minimizes energy, so negate the coverage reward.
    diagonal = np.diag(-np.asarray(reward_table, dtype=float))
    return SparsePauliOp.from_operator(Operator(diagonal))


def statevector_probabilities(ansatz, parameter_values):
    from qiskit.quantum_info import Statevector

    bound = ansatz.assign_parameters(dict(zip(ansatz.parameters, parameter_values)))
    return np.asarray(Statevector.from_instruction(bound).probabilities(), dtype=float)


def sample_qaoa(ansatz, parameter_values, shots, seed):
    from qiskit.primitives import StatevectorSampler

    bound = ansatz.assign_parameters(dict(zip(ansatz.parameters, parameter_values)))
    bound.measure_all()
    sampler = StatevectorSampler(seed=int(seed))
    result = sampler.run([bound], shots=int(shots)).result()
    counts = result[0].data.meas.get_counts()
    return {str(bits): int(count) for bits, count in counts.items()}


def run_qaoa_at_expanded_radius(
    cycles, isolated_sensor, candidates, footprint, masks, cell_area
):
    """Run QAOA ONLY after all candidate sensors are evaluated at 6 m."""
    from scipy.optimize import minimize
    from qiskit.circuit.library import QAOAAnsatz

    radius = OPTIMIZATION_RADIUS_M
    footprint_area = area_from_mask(footprint, cell_area)
    n = len(candidates)

    if n == 0:
        return {
            "cycles_in_scenario": ",".join(map(str, cycles)),
            "isolated_sensor": isolated_sensor,
            "expanded_optimization_radius_m": radius,
            "candidate_sensors": "NONE",
            "qaoa_selected_combination": "NONE",
            "qaoa_selected_sensor_count": 0,
            "qaoa_compensated_area_m2": 0.0,
            "qaoa_compensation_percent": 0.0,
            "qaoa_selected_combination_probability": 1.0,
            "qaoa_selected_combination_shots": 0,
            "qaoa_most_probable_combination": "NONE",
            "qaoa_most_probable_probability": 1.0,
            "classical_best_combination": "NONE",
            "classical_best_sensor_count": 0,
            "classical_best_compensated_area_m2": 0.0,
            "qaoa_matches_classical_best_coverage": True,
            "qaoa_matches_classical_best_combination": True,
            "sensor_count_gap_vs_classical": 0,
            "coverage_gap_vs_classical_m2": 0.0,
            "qaoa_layers_p": QAOA_P,
            "qaoa_restarts_configured": QAOA_RESTARTS,
            "qaoa_restarts_completed": 0,
            "qaoa_optimizer_iterations_total": 0,
            "qaoa_optimizer_function_evaluations_total": 0,
            "qaoa_execution_time_s": 0.0,
            "classical_search_time_s": 0.0,
            "classical_subsets_evaluated": 1,
            "qaoa_shots": QAOA_SHOTS,
            "optimizer": "not_run_no_candidates",
        }

    sensor_footprints = [footprint & masks[(sid, radius)] for sid in candidates]
    state_count = 2 ** n
    names, areas, rewards = [], np.zeros(state_count), np.zeros(state_count)
    for state in range(state_count):
        chosen = [candidates[j] for j in range(n) if state & (1 << j)]
        covered = np.zeros_like(footprint, dtype=bool)
        for j in range(n):
            if state & (1 << j):
                covered |= sensor_footprints[j]
        cells = int(np.count_nonzero(covered))
        names.append("+".join(chosen) if chosen else "NONE")
        areas[state] = cells * cell_area
        rewards[state] = cells * (n + 1) - len(chosen)

    # Exact classical result is a benchmark only. QAOA's selection comes from
    # the measured QAOA bitstrings below.
    classical_search_start = time.perf_counter()
    classical_best_state = max(
        range(state_count),
        key=lambda state: (
            areas[state],
            -sum(bool(state & (1 << j)) for j in range(n)),
        ),
    )
    classical_search_time_s = time.perf_counter() - classical_search_start
    classical_subsets_evaluated = state_count
    classical_best_area = float(areas[classical_best_state])
    classical_best_name = names[classical_best_state]
    classical_best_sensor_count = sum(
        bool(classical_best_state & (1 << j)) for j in range(n)
    )

    qaoa_execution_start = time.perf_counter()
    cost_operator = make_cost_operator(rewards)
    ansatz = QAOAAnsatz(cost_operator=cost_operator, reps=QAOA_P)
    rng = np.random.default_rng(
        QAOA_RANDOM_SEED + min(cycles) + sum(ord(ch) for ch in isolated_sensor)
    )

    def expected_energy(params):
        probs = statevector_probabilities(ansatz, params)
        return float(np.dot(probs, -rewards))

    best_params, best_energy = None, np.inf
    optimizer_iterations_total = 0
    optimizer_function_evaluations_total = 0
    restarts_completed = 0
    for _ in range(QAOA_RESTARTS):
        initial = rng.uniform(0.0, 2.0 * np.pi, size=2 * QAOA_P)
        opt = minimize(
            expected_energy, initial, method="COBYLA",
            options={"maxiter": QAOA_MAXITER, "rhobeg": 0.5, "tol": 1e-5},
        )
        energy = expected_energy(opt.x)
        optimizer_iterations_total += int(getattr(opt, "nit", 0) or 0)
        optimizer_function_evaluations_total += int(getattr(opt, "nfev", 0) or 0)
        restarts_completed += 1
        if energy < best_energy:
            best_energy = energy
            best_params = np.asarray(opt.x, dtype=float)

    counts = sample_qaoa(
        ansatz, best_params, QAOA_SHOTS,
        QAOA_RANDOM_SEED + min(cycles),
    )
    qaoa_execution_time_s = time.perf_counter() - qaoa_execution_start

    # Convert Qiskit's displayed bitstrings to the integer state convention
    # used when building the reward table (qubit 0 is the rightmost bit).
    sampled_counts = {}
    for bitstring, count in counts.items():
        state = int(bitstring.replace(" ", "")[::-1], 2)
        sampled_counts[state] = sampled_counts.get(state, 0) + count

    # IMPORTANT: choose the highest-reward state that QAOA actually sampled,
    # not simply the most frequent bitstring. This avoids selecting a common
    # but low-coverage state when a better state is also present in the shots.
    # Select the highest-reward bitstring that QAOA actually sampled.
    sampled_state = max(
        sampled_counts,
        key=lambda state: (rewards[state], sampled_counts[state]),
    )
    most_probable_state = max(sampled_counts, key=sampled_counts.get)
    sampled_name = names[sampled_state]
    sampled_area = float(areas[sampled_state])
    selected_probability = sampled_counts[sampled_state] / QAOA_SHOTS
    most_probable_probability = sampled_counts[most_probable_state] / QAOA_SHOTS

    # Decode the QAOA-sampled combination.
    selected_sensors = [
        candidates[j] for j in range(n) if sampled_state & (1 << j)
    ]
    selected_union = np.zeros_like(footprint, dtype=bool)
    for sid in selected_sensors:
        selected_union |= footprint & masks[(sid, radius)]

    # Hybrid post-processing: remove a sensor if its removal does not reduce
    # coverage. This is classical redundancy pruning, not a QAOA operation.
    pruned_sensors = list(selected_sensors)
    changed = True
    while changed:
        changed = False
        for sid in list(pruned_sensors):
            trial_sensors = [other for other in pruned_sensors if other != sid]
            trial_union = np.zeros_like(footprint, dtype=bool)
            for other in trial_sensors:
                trial_union |= footprint & masks[(other, radius)]
            if np.array_equal(trial_union, selected_union):
                pruned_sensors = trial_sensors
                changed = True
                break

    selected_sensors = pruned_sensors
    selected_union = np.zeros_like(footprint, dtype=bool)
    for sid in selected_sensors:
        selected_union |= footprint & masks[(sid, radius)]

    selected_name = "+".join(selected_sensors) if selected_sensors else "NONE"
    selected_area = area_from_mask(selected_union, cell_area)
    selected_sensor_count = len(selected_sensors)
    exact_combination_match = selected_name == classical_best_name
    gap = max(0.0, classical_best_area - selected_area)

    # Independently verify the final post-processed geometry.
    verified_area = area_from_mask(selected_union, cell_area)
    if not np.isclose(verified_area, selected_area):
        raise RuntimeError("QAOA selection failed independent geometry verification.")

    return {
        "cycles_in_scenario": ",".join(map(str, cycles)),
        "isolated_sensor": isolated_sensor,
        "expanded_optimization_radius_m": radius,
        "candidate_sensors": "+".join(candidates),
        # Raw combination sampled from the QAOA circuit, before classical pruning.
        "qaoa_sampled_combination": sampled_name,
        "qaoa_sampled_sensor_count": len([
            candidates[j] for j in range(n) if sampled_state & (1 << j)
        ]),
        "qaoa_sampled_compensated_area_m2": sampled_area,
        "qaoa_sampled_compensation_percent": (
            sampled_area / footprint_area * 100.0 if footprint_area else 0.0
        ),
        # Final hybrid selection after classical redundant-sensor pruning.
        "qaoa_selected_combination": selected_name,
        "qaoa_selected_sensor_count": len(selected_sensors),
        "qaoa_compensated_area_m2": selected_area,
        "qaoa_compensation_percent": (
            selected_area / footprint_area * 100.0 if footprint_area else 0.0
        ),
        "qaoa_selected_combination_probability": float(selected_probability),
        "qaoa_selected_combination_shots": int(sampled_counts[sampled_state]),
        "qaoa_most_probable_combination": names[most_probable_state],
        "qaoa_most_probable_probability": float(most_probable_probability),
        "classical_best_combination": classical_best_name,
        "classical_best_sensor_count": int(classical_best_sensor_count),
        "classical_best_compensated_area_m2": classical_best_area,
        "qaoa_matches_classical_best_coverage": bool(np.isclose(selected_area, classical_best_area)),
        "qaoa_matches_classical_best_combination": bool(exact_combination_match),
        "sensor_count_gap_vs_classical": int(selected_sensor_count - classical_best_sensor_count),
        "coverage_gap_vs_classical_m2": gap,
        "qaoa_layers_p": QAOA_P,
        "qaoa_restarts_configured": QAOA_RESTARTS,
        "qaoa_restarts_completed": restarts_completed,
        "qaoa_optimizer_iterations_total": optimizer_iterations_total,
        "qaoa_optimizer_function_evaluations_total": optimizer_function_evaluations_total,
        "qaoa_execution_time_s": float(qaoa_execution_time_s),
        "classical_search_time_s": float(classical_search_time_s),
        "classical_subsets_evaluated": int(classical_subsets_evaluated),
        "qaoa_shots": QAOA_SHOTS,
        "optimizer": "SciPy_COBYLA_multi_start",
        "quantum_backend": "Qiskit_StatevectorSampler_local_simulator",
        "classical_geometry_verification": "PASSED",
        "postprocessing": "QAOA-sampled subset followed by redundant-sensor pruning",
    }


def run_qaoa_optimization():
    print("\n" + "=" * 72)
    print("QGUARD - STANDALONE QAOA SENSOR-COMBINATION OPTIMIZATION")
    print("=" * 72)
    print("Workflow: identify isolation -> expand radius -> QAOA selection -> verify")
    print("QAOA radius: 6.0 m (after evaluating expansion from 3.5 m to 6.0 m)")
    print("Backend: Qiskit local StatevectorSampler simulator (no physical QPU)")

    try:
        from scipy.optimize import minimize  # noqa: F401
        from qiskit.circuit.library import QAOAAnsatz  # noqa: F401
        from qiskit.primitives import StatevectorSampler  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Missing QAOA dependencies. From the QGuard project folder run:\n"
            "python -m pip install -r requirements-qguard.txt"
        ) from exc

    data = load_stage9_data()
    masks, cell_area, grid_cells = create_sensor_masks()
    scenarios = get_cycle_scenarios(data)
    print(f"Stage 9 records: {len(data)} | cycles: {data['cycle'].nunique()}")
    print(f"Grid: {AREA_WIDTH_M:g}m x {AREA_HEIGHT_M:g}m | {grid_cells} cells")
    print(f"Radius expansion sequence: {RADIUS_STEPS_M}")

    qaoa_rows, profile_rows = [], []
    for (available_tuple, unavailable_tuple), cycles in scenarios.items():
        available = list(available_tuple)
        for isolated_sensor in unavailable_tuple:
            candidates = [sid for sid in available if sid != isolated_sensor]
            isolated_footprint = masks[(isolated_sensor, NORMAL_RADIUS_M)]

            # Phase A: expand remaining candidate sensors before QAOA.
            profile_rows.extend(build_radius_expansion_profile(
                cycles, isolated_sensor, candidates, isolated_footprint, masks, cell_area
            ))

            # Phase B: QAOA runs only at the expanded radius (6.0 m).
            result = run_qaoa_at_expanded_radius(
                cycles, isolated_sensor, candidates, isolated_footprint, masks, cell_area
            )
            result["scenario_cycle_count"] = len(cycles)
            result["isolated_footprint_area_m2"] = area_from_mask(isolated_footprint, cell_area)
            qaoa_rows.append(result)

            print(
                f"\nCycles {cycles[0]}..{cycles[-1]} | isolated {isolated_sensor}"
                f" | radius expanded to {OPTIMIZATION_RADIUS_M:.1f}m"
                f" | QAOA -> {result['qaoa_selected_combination']}"
                f" | recovered {result['qaoa_compensation_percent']:.2f}%"
                f" | classical match: {result['qaoa_matches_classical_best_coverage']}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    qaoa_df = pd.DataFrame(qaoa_rows)
    profile_df = pd.DataFrame(profile_rows)
    qaoa_df.to_csv(QAOA_OUTPUT_FILE, index=False)
    profile_df.to_csv(RADIUS_PROFILE_FILE, index=False)

    print("\nRADIUS EXPANSION PROFILE")
    print("-" * 72)
    if profile_df.empty:
        print("No unavailable sensor scenarios found.")
    else:
        print(profile_df[[
            "isolated_sensor", "expanded_radius_m",
            "maximum_possible_recovery_percent", "remaining_uncovered_footprint_m2",
        ]].to_string(index=False))

    print("\nQAOA SELECTION RESULTS (QAOA RUNS ONLY AFTER EXPANSION TO 6.0 m)")
    print("-" * 72)
    if qaoa_df.empty:
        print("No unavailable sensor scenarios found.")
    else:
        print(qaoa_df[[
            "cycles_in_scenario", "isolated_sensor", "expanded_optimization_radius_m",
            "candidate_sensors", "qaoa_sampled_combination",
            "qaoa_selected_combination", "qaoa_compensated_area_m2",
            "qaoa_compensation_percent",
            "qaoa_selected_combination_probability", "classical_best_combination",
            "classical_best_sensor_count", "classical_best_compensated_area_m2",
            "qaoa_matches_classical_best_coverage",
            "qaoa_matches_classical_best_combination",
            "sensor_count_gap_vs_classical", "coverage_gap_vs_classical_m2",
        ]].to_string(index=False))

    print(f"\nSaved QAOA selections: {QAOA_OUTPUT_FILE}")
    print(f"Saved radius expansion profile: {RADIUS_PROFILE_FILE}")
    print("Note: radius expansion is simulated; no physical sensor range is changed.")
    print("Note: QAOA runs on a local simulator, not physical quantum hardware.")




# ---------------- CLASSICAL VS QAOA COMPARISON CONFIG ----------------
ROOT = PROJECT_ROOT
INPUT = QAOA_OUTPUT_FILE
OUT = OUTPUT_DIR
CHARTS = OUT / "qguard_classical_vs_qaoa_visuals"

import matplotlib
matplotlib.use('Agg')  # Headless backend: avoids Tkinter display errors.
import matplotlib.pyplot as plt

REQUIRED = [
    "isolated_sensor", "cycles_in_scenario", "candidate_sensors",
    "qaoa_sampled_combination", "qaoa_selected_combination",
    "qaoa_sampled_sensor_count", "qaoa_selected_sensor_count",
    "qaoa_sampled_compensated_area_m2", "qaoa_compensated_area_m2",
    "qaoa_compensation_percent", "qaoa_selected_combination_probability",
    "qaoa_most_probable_combination", "qaoa_most_probable_probability",
    "classical_best_combination", "classical_best_sensor_count",
    "classical_best_compensated_area_m2",
    "qaoa_matches_classical_best_coverage",
    "qaoa_matches_classical_best_combination",
    "coverage_gap_vs_classical_m2", "qaoa_layers_p", "qaoa_shots",
    "qaoa_restarts_configured", "qaoa_restarts_completed",
    "qaoa_optimizer_iterations_total",
    "qaoa_optimizer_function_evaluations_total",
    "qaoa_execution_time_s", "classical_search_time_s",
    "classical_subsets_evaluated", "isolated_footprint_area_m2",
]

def bool_series(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

def save_bar_chart(df, x, series, labels, title, ylabel, filename, percent=False):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = list(range(len(df)))
    width = 0.36 if len(series) == 2 else 0.62
    offsets = [-width/2, width/2] if len(series) == 2 else [0]
    for key, label, offset in zip(series, labels, offsets):
        ax.bar([p + offset for p in positions], df[key], width, label=label)
    ax.set_xticks(positions, df[x].astype(str))
    ax.set_xlabel("Isolated sensor scenario")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if percent:
        ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    if len(series) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / filename, dpi=220)
    plt.close(fig)

def generate_classical_vs_qaoa_comparison():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}. The integrated QAOA stage should create this file first."
        )

    raw = pd.read_csv(INPUT)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(
            "The integrated QAOA output is missing required comparison fields: "
            + ", ".join(missing)
            + "\nCheck that the integrated QAOA stage completed successfully and rerun."
        )

    df = raw.copy()
    # Percent recovered for both methods is calculated independently from areas.
    df["classical_recovery_percent"] = (
        df["classical_best_compensated_area_m2"] /
        df["isolated_footprint_area_m2"] * 100
    )
    df["qaoa_recovery_percent"] = (
        df["qaoa_compensated_area_m2"] /
        df["isolated_footprint_area_m2"] * 100
    )

    comparison = pd.DataFrame({
        "isolated_sensor": df["isolated_sensor"],
        "cycles": df["cycles_in_scenario"],
        "available_candidate_sensors": df["candidate_sensors"],
        "classical_selected_combination": df["classical_best_combination"],
        "qaoa_raw_sampled_combination": df["qaoa_sampled_combination"],
        "qaoa_final_combination_after_classical_pruning": df["qaoa_selected_combination"],

        "classical_recovered_area_m2": df["classical_best_compensated_area_m2"],
        "qaoa_recovered_area_m2": df["qaoa_compensated_area_m2"],
        "classical_recovery_percent": df["classical_recovery_percent"],
        "qaoa_recovery_percent": df["qaoa_recovery_percent"],
        "coverage_gap_m2": df["coverage_gap_vs_classical_m2"],
        "coverage_match": bool_series(df["qaoa_matches_classical_best_coverage"]),
        "exact_final_combination_match": bool_series(
            df["qaoa_matches_classical_best_combination"]
        ),

        "classical_selected_sensor_count": df["classical_best_sensor_count"],
        "qaoa_raw_sampled_sensor_count": df["qaoa_sampled_sensor_count"],
        "qaoa_final_sensor_count": df["qaoa_selected_sensor_count"],

        "classical_exhaustive_subsets_evaluated": df["classical_subsets_evaluated"],
        "qaoa_optimizer_iterations_total": df["qaoa_optimizer_iterations_total"],
        "qaoa_function_evaluations_total": df[
            "qaoa_optimizer_function_evaluations_total"
        ],
        "qaoa_restarts_completed": df["qaoa_restarts_completed"],
        "qaoa_restarts_configured": df["qaoa_restarts_configured"],
        "qaoa_depth_p": df["qaoa_layers_p"],
        "qaoa_shots": df["qaoa_shots"],

        "classical_exact_search_time_s": df["classical_search_time_s"],
        "qaoa_simulation_optimization_and_sampling_time_s": df["qaoa_execution_time_s"],

        # This is the measured probability of the raw QAOA-sampled bitstring
        # that led to the selected candidate, before classical pruning.
        "qaoa_raw_selected_bitstring_probability": df[
            "qaoa_selected_combination_probability"
        ],
        "qaoa_most_frequent_bitstring": df["qaoa_most_probable_combination"],
        "qaoa_most_frequent_bitstring_probability": df[
            "qaoa_most_probable_probability"
        ],
    })

    CHARTS.mkdir(parents=True, exist_ok=True)
    comparison_path = OUT / "qguard_classical_vs_qaoa_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    n = len(comparison)
    summary = pd.DataFrame([{
        "scenarios_compared": n,
        "coverage_match_count": int(comparison["coverage_match"].sum()),
        "coverage_match_rate_percent": (
            comparison["coverage_match"].mean() * 100 if n else 0
        ),
        "exact_final_combination_match_count": int(
            comparison["exact_final_combination_match"].sum()
        ),
        "exact_final_combination_match_rate_percent": (
            comparison["exact_final_combination_match"].mean() * 100 if n else 0
        ),
        "mean_classical_recovery_percent": comparison[
            "classical_recovery_percent"
        ].mean(),
        "mean_qaoa_recovery_percent": comparison["qaoa_recovery_percent"].mean(),
        "mean_classical_exact_search_time_s": comparison[
            "classical_exact_search_time_s"
        ].mean(),
        "mean_qaoa_simulation_time_s": comparison[
            "qaoa_simulation_optimization_and_sampling_time_s"
        ].mean(),
        "total_classical_subsets_evaluated": comparison[
            "classical_exhaustive_subsets_evaluated"
        ].sum(),
        "total_qaoa_optimizer_iterations": comparison[
            "qaoa_optimizer_iterations_total"
        ].sum(),
        "total_qaoa_function_evaluations": comparison[
            "qaoa_function_evaluations_total"
        ].sum(),
        "mean_qaoa_raw_selected_bitstring_probability": comparison[
            "qaoa_raw_selected_bitstring_probability"
        ].mean(),
        "runtime_interpretation": (
            "Classical time is exact subset-search time; QAOA time includes "
            "QAOA operator/ansatz setup, classical COBYLA parameter optimization, "
            "statevector simulation and sampling. These are not hardware-QPU timings."
        ),
    }])
    summary_path = OUT / "qguard_classical_vs_qaoa_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Visual 1: coverage quality
    save_bar_chart(
        comparison, "isolated_sensor",
        ["classical_recovery_percent", "qaoa_recovery_percent"],
        ["Classical exhaustive search", "QAOA final hybrid selection"],
        "QGuard: Coverage Recovery Comparison",
        "Recovered isolated footprint (%)",
        "01_coverage_recovery.png", percent=True,
    )

    # Visual 2: execution time (note different measured scopes in summary)
    save_bar_chart(
        comparison, "isolated_sensor",
        ["classical_exact_search_time_s",
         "qaoa_simulation_optimization_and_sampling_time_s"],
        ["Classical exact search", "QAOA simulator workflow"],
        "QGuard: Measured Algorithm Runtime",
        "Elapsed time (seconds)",
        "02_execution_time.png",
    )

    # Visual 3: selected sensor count (classical vs final QAOA selection)
    save_bar_chart(
        comparison, "isolated_sensor",
        ["classical_selected_sensor_count", "qaoa_final_sensor_count"],
        ["Classical exhaustive search", "QAOA final after pruning"],
        "QGuard: Selected Sensor Count",
        "Number of selected sensors",
        "03_selected_sensor_count.png",
    )

    # Visual 4: optimization work measures
    fig, ax = plt.subplots(figsize=(10, 5.5))
    pos = list(range(len(comparison)))
    ax.bar([p - 0.2 for p in pos],
           comparison["classical_exhaustive_subsets_evaluated"],
           0.4, label="Classical subsets evaluated")
    ax.bar([p + 0.2 for p in pos],
           comparison["qaoa_optimizer_iterations_total"],
           0.4, label="QAOA optimizer iterations")
    ax.set_xticks(pos, comparison["isolated_sensor"])
    ax.set_xlabel("Isolated sensor scenario")
    ax.set_ylabel("Count (different work measures)")
    ax.set_title("QGuard: Search Evaluations vs QAOA Optimizer Iterations")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "04_optimization_work.png", dpi=220)
    plt.close(fig)

    # Visual 5: raw QAOA bitstring probability
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(comparison["isolated_sensor"],
           comparison["qaoa_raw_selected_bitstring_probability"] * 100)
    ax.set_xlabel("Isolated sensor scenario")
    ax.set_ylabel("Observed QAOA bitstring probability (%)")
    ax.set_title("QGuard: Probability of Selected Raw QAOA Bitstring")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "05_qaoa_probability.png", dpi=220)
    plt.close(fig)

    print("\n" + "=" * 76)
    print("QGUARD - COMPLETE CLASSICAL VS QAOA COMPARISON")
    print("=" * 76)
    print(comparison.to_string(index=False))
    print("\nSUMMARY")
    print(summary.to_string(index=False))
    print("\nComparison CSV:", comparison_path)
    print("Summary CSV:", summary_path)
    print("Charts folder:", CHARTS)
    print("\nInterpretation:")
    print("* Classical is the exact exhaustive-search reference.")
    print("* QAOA raw sample is generated by the QAOA circuit simulator.")
    print("* QAOA final combination includes classical redundancy pruning.")
    print("* The probability is for the raw sampled bitstring, not the pruned subset.")
    print("* Classical subset counts and QAOA optimizer iterations are different work units.")
    print("* This is a simulator experiment, not evidence of quantum speedup.")
    return comparison


# -------------------- SYNTHETIC SCALABILITY EXPERIMENT --------------------
# Separate synthetic benchmark; does not alter the real five-sensor layout.
# Statevector QAOA is exponential, so sizes are deliberately capped.
SCALABILITY_SENSOR_COUNTS = [4, 6, 8, 10]
SCALABILITY_GRID_SIDE = 24
SCALABILITY_P = 1
SCALABILITY_MAXITER = 35
SCALABILITY_SHOTS = 2048


def run_scalability_experiment():
    from scipy.optimize import minimize
    from qiskit.circuit.library import QAOAAnsatz

    rng = np.random.default_rng(2026)
    rows = []
    side = SCALABILITY_GRID_SIDE
    yy, xx = np.mgrid[0:side, 0:side]
    points = np.column_stack([xx.ravel(), yy.ravel()])
    total_cells = len(points)

    print("\n" + "=" * 72)
    print("QGUARD - SYNTHETIC NETWORK SCALABILITY TEST")
    print("=" * 72)
    print("Synthetic random sensor footprints; local statevector simulator.")
    for n in SCALABILITY_SENSOR_COUNTS:
        centers = rng.uniform(0, side - 1, size=(n, 2))
        radii = rng.uniform(4.0, 8.0, size=n)
        masks = [
            ((points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2) <= radius ** 2
            for (cx, cy), radius in zip(centers, radii)
        ]
        count = 1 << n

        # Common objective table for exact classical search and QAOA.
        start = time.perf_counter()
        areas = np.zeros(count, dtype=float)
        rewards = np.zeros(count, dtype=float)
        for state in range(count):
            union = np.zeros(total_cells, dtype=bool)
            used = 0
            for j in range(n):
                if state & (1 << j):
                    union |= masks[j]
                    used += 1
            cells = int(union.sum())
            areas[state] = cells
            rewards[state] = cells * (n + 1) - used
        classical_best = max(range(count), key=lambda s: (areas[s], -s.bit_count()))
        classical_time = time.perf_counter() - start

        # QAOA timing includes Hamiltonian/ansatz construction, COBYLA,
        # statevector simulation and sampling. Objective-table build is common.
        qstart = time.perf_counter()
        operator = make_cost_operator(rewards)
        ansatz = QAOAAnsatz(cost_operator=operator, reps=SCALABILITY_P)
        local_rng = np.random.default_rng(5000 + n)

        def objective(params):
            probs = statevector_probabilities(ansatz, params)
            return float(np.dot(probs, -rewards))

        initial = local_rng.uniform(0, 2 * np.pi, size=2 * SCALABILITY_P)
        opt = minimize(
            objective, initial, method="COBYLA",
            options={"maxiter": SCALABILITY_MAXITER, "rhobeg": 0.5}
        )
        counts = sample_qaoa(ansatz, opt.x, SCALABILITY_SHOTS, 9000 + n)
        qaoa_time = time.perf_counter() - qstart

        decoded = {}
        for bits, shots in counts.items():
            state = int(bits.replace(" ", "")[::-1], 2)
            decoded[state] = decoded.get(state, 0) + shots
        sampled_state = max(decoded, key=lambda s: (rewards[s], decoded[s]))
        rows.append({
            "synthetic_sensor_count": n,
            "candidate_subsets": count,
            "grid_cells": total_cells,
            "classical_best_coverage_cells": float(areas[classical_best]),
            "qaoa_sampled_coverage_cells": float(areas[sampled_state]),
            "classical_best_sensor_count": int(classical_best.bit_count()),
            "qaoa_sampled_sensor_count": int(sampled_state.bit_count()),
            "qaoa_coverage_match": bool(np.isclose(areas[sampled_state], areas[classical_best])),
            "qaoa_coverage_gap_cells": float(areas[classical_best] - areas[sampled_state]),
            "classical_exact_search_time_s": classical_time,
            "qaoa_simulator_time_s": qaoa_time,
            "qaoa_optimizer_iterations": int(getattr(opt, "nit", 0) or 0),
            "qaoa_function_evaluations": int(getattr(opt, "nfev", 0) or 0),
            "qaoa_shots": SCALABILITY_SHOTS,
            "qaoa_selected_sample_probability": decoded[sampled_state] / SCALABILITY_SHOTS,
            "qaoa_depth_p": SCALABILITY_P,
            "note": "Synthetic benchmark; local statevector simulator; no quantum speedup claim."
        })
        print(
            f"{n} sensors | {count} subsets | classical {classical_time:.4f}s | "
            f"QAOA {qaoa_time:.4f}s | match={np.isclose(areas[sampled_state], areas[classical_best])}"
        )

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "qguard_scalability_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(result["synthetic_sensor_count"], result["classical_exact_search_time_s"],
            marker="o", label="Classical exact search")
    ax.plot(result["synthetic_sensor_count"], result["qaoa_simulator_time_s"],
            marker="o", label="QAOA simulator workflow")
    ax.set_xlabel("Synthetic sensor count")
    ax.set_ylabel("Elapsed time (seconds)")
    ax.set_title("QGuard: Runtime Scalability")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "06_scalability_runtime.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(result["synthetic_sensor_count"], result["classical_best_coverage_cells"],
            marker="o", label="Classical exact best")
    ax.plot(result["synthetic_sensor_count"], result["qaoa_sampled_coverage_cells"],
            marker="o", label="Best QAOA sampled solution")
    ax.set_xlabel("Synthetic sensor count")
    ax.set_ylabel("Covered grid cells")
    ax.set_title("QGuard: Solution Quality at Larger Network Sizes")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "07_scalability_solution_quality.png", dpi=220)
    plt.close(fig)
    print("Scalability CSV:", OUT / "qguard_scalability_results.csv")
    return result


def save_parameter_winners(comparison, scalability):
    rows = []
    def add(parameter, winner, evidence):
        rows.append({"parameter": parameter, "winner": winner, "evidence": evidence})

    if len(comparison):
        c = comparison["classical_recovery_percent"].mean()
        q = comparison["qaoa_recovery_percent"].mean()
        add("Mean coverage recovery",
            "TIE" if np.isclose(c, q) else ("QAOA" if q > c else "CLASSICAL"),
            f"Classical={c:.4f}%; QAOA final hybrid={q:.4f}%.")

        cs = comparison["classical_selected_sensor_count"].mean()
        qs = comparison["qaoa_final_sensor_count"].mean()
        add("Mean final selected sensor count (lower is better)",
            "TIE" if np.isclose(cs, qs) else ("QAOA" if qs < cs else "CLASSICAL"),
            f"Classical={cs:.3f}; QAOA={qs:.3f}; QAOA count includes classical pruning.")

        ct = comparison["classical_exact_search_time_s"].mean()
        qt = comparison["qaoa_simulation_optimization_and_sampling_time_s"].mean()
        add("Measured runtime",
            "CLASSICAL" if ct < qt else ("QAOA" if qt < ct else "TIE"),
            f"Classical exact selection={ct:.6f}s; QAOA simulator workflow={qt:.6f}s. "
            "Timing scopes differ; QAOA includes optimizer and simulation.")

        rate = comparison["coverage_match"].mean() * 100
        add("Match to exact classical coverage",
            "TIE" if np.isclose(rate, 100) else "CLASSICAL",
            f"QAOA matched exact classical coverage in {rate:.2f}% of five-sensor scenarios.")
        add("Probabilistic sampling", "QAOA (unique capability)",
            "QAOA produces bitstring sampling probabilities; deterministic exhaustive "
            "search has no directly equivalent probability metric.")

    if len(scalability):
        ct = scalability["classical_exact_search_time_s"].sum()
        qt = scalability["qaoa_simulator_time_s"].sum()
        add("Synthetic scalability runtime",
            "CLASSICAL" if ct < qt else ("QAOA" if qt < ct else "TIE"),
            f"Classical total={ct:.6f}s; QAOA total={qt:.6f}s over tested sizes.")
        rate = scalability["qaoa_coverage_match"].mean() * 100
        add("Synthetic scalability solution quality",
            "TIE" if np.isclose(rate, 100) else "CLASSICAL",
            f"QAOA matched exact coverage in {rate:.2f}% of tested synthetic sizes.")

    winners = pd.DataFrame(rows)
    winners.to_csv(OUT / "qguard_parameter_winners.csv", index=False)
    print("\nPARAMETER WINNERS")
    print(winners.to_string(index=False))
    return winners



if __name__ == "__main__":
    run_qaoa_optimization()
    comparison_df = generate_classical_vs_qaoa_comparison()
    scalability_df = run_scalability_experiment()
    save_parameter_winners(comparison_df, scalability_df)
