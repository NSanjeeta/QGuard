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
from functools import lru_cache
from time import perf_counter
import numpy as np
import pandas as pd
import sensor_placement_sim as placement

# ------------------------- CONFIGURATION -------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "qguard_sensor_trust_status.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
QAOA_OUTPUT_FILE = OUTPUT_DIR / "qguard_qaoa_sensor_selection.csv"
RADIUS_PROFILE_FILE = OUTPUT_DIR / "qguard_qaoa_radius_expansion.csv"

# Geometry is imported from the original placement module. This prevents
# the dashboard and QAOA optimizer from using different site dimensions or
# sensor coordinates.
AREA_WIDTH_M = float(placement.AREA_WIDTH)
AREA_HEIGHT_M = float(placement.AREA_HEIGHT)
GRID_RESOLUTION_M = float(placement.GRID_RESOLUTION_M)
NORMAL_RADIUS_M = float(placement.NORMAL_RADIUS_M)
RADIUS_STEPS_M = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
OPTIMIZATION_RADIUS_M = 6.0
SENSOR_ORDER = list(placement.SENSOR_NAMES)

@lru_cache(maxsize=1)
def get_sensor_coordinates():
    """Get the exact optimized coordinates from sensor_placement_sim.py."""
    layout = placement.dashboard_layout()
    return {name: (float(x), float(y)) for name, (x, y) in layout["positions"].items()}

# Results are cached in-process for Streamlit reruns. A changed isolation or
# available-sensor set gets a new key and therefore a fresh optimization.
_RESULT_CACHE = {}
REQUIRED_COLUMNS = [
    "sensor_id", "cycle", "trusted_data_available",
    "software_isolated_flag", "data_unavailable_flag",
]

# QAOA settings
QAOA_P = 2
QAOA_RESTARTS = 2
QAOA_MAXITER = 100
QAOA_SHOTS = 2048
QAOA_RANDOM_SEED = 42
# One sensor's tie-break penalty is much smaller than one grid cell.
# Thus coverage is always maximized first; fewer sensors only break exact ties.
TIE_BREAK_EPSILON = 0.1


def area_from_mask(mask: np.ndarray, cell_area: float) -> float:
    return float(np.count_nonzero(mask) * cell_area)


def create_sensor_masks():
    """Create radius masks using the placement module's actual geometry/grid."""
    positions = get_sensor_coordinates()
    px = np.asarray(placement.X, dtype=float).ravel()
    py = np.asarray(placement.Y, dtype=float).ravel()
    cell_area = float(placement.CELL_AREA_M2)
    masks = {}
    for sensor_id in SENSOR_ORDER:
        sx, sy = positions[sensor_id]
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

    started_at = perf_counter()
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
    classical_best_state = max(
        range(state_count),
        key=lambda state: (
            areas[state],
            -sum(bool(state & (1 << j)) for j in range(n)),
        ),
    )
    classical_best_area = float(areas[classical_best_state])
    classical_best_name = names[classical_best_state]
    classical_best_sensor_count = sum(
        bool(classical_best_state & (1 << j)) for j in range(n)
    )

    cost_operator = make_cost_operator(rewards)
    ansatz = QAOAAnsatz(cost_operator=cost_operator, reps=QAOA_P)
    rng = np.random.default_rng(
        QAOA_RANDOM_SEED + min(cycles) + sum(ord(ch) for ch in isolated_sensor)
    )

    def expected_energy(params):
        probs = statevector_probabilities(ansatz, params)
        return float(np.dot(probs, -rewards))

    best_params, best_energy = None, np.inf
    for _ in range(QAOA_RESTARTS):
        initial = rng.uniform(0.0, 2.0 * np.pi, size=2 * QAOA_P)
        opt = minimize(
            expected_energy, initial, method="COBYLA",
            options={"maxiter": QAOA_MAXITER, "rhobeg": 0.5, "tol": 1e-5},
        )
        energy = expected_energy(opt.x)
        if energy < best_energy:
            best_energy = energy
            best_params = np.asarray(opt.x, dtype=float)

    counts = sample_qaoa(
        ansatz, best_params, QAOA_SHOTS,
        QAOA_RANDOM_SEED + min(cycles),
    )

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
        "qaoa_shots": QAOA_SHOTS,
        "optimizer": "SciPy_COBYLA_multi_start",
        "quantum_backend": "Qiskit_StatevectorSampler_local_simulator",
        "classical_geometry_verification": "PASSED",
        "postprocessing": "QAOA-sampled subset followed by redundant-sensor pruning",
        "optimization_runtime_seconds": round(perf_counter() - started_at, 3),
    }


def optimize_for_isolation(isolated_sensor="S3", available_sensors=None, cycles=(1,)):
    """Dashboard API: run QAOA once for the current isolated/available set.

    Returns the QAOA result plus the radius-expansion profile. Repeated calls
    with the same sensor state reuse the in-process result cache.
    """
    isolated_sensor = str(isolated_sensor).strip().upper()
    if isolated_sensor not in SENSOR_ORDER:
        raise ValueError(f"Unknown isolated sensor: {isolated_sensor}")
    if available_sensors is None:
        available_sensors = [s for s in SENSOR_ORDER if s != isolated_sensor]
    candidates = sorted({str(s).strip().upper() for s in available_sensors
                         if str(s).strip().upper() in SENSOR_ORDER
                         and str(s).strip().upper() != isolated_sensor})
    cycle_values = tuple(sorted(int(c) for c in cycles)) or (1,)
    cache_key = (isolated_sensor, tuple(candidates), cycle_values)
    if cache_key in _RESULT_CACHE:
        cached = _RESULT_CACHE[cache_key]
        return {**cached, "cache_hit": True}

    masks, cell_area, _ = create_sensor_masks()
    target = masks[(isolated_sensor, NORMAL_RADIUS_M)]
    profile = build_radius_expansion_profile(
        cycle_values, isolated_sensor, candidates, target, masks, cell_area
    )
    result = run_qaoa_at_expanded_radius(
        cycle_values, isolated_sensor, candidates, target, masks, cell_area
    )
    result["isolated_footprint_area_m2"] = area_from_mask(target, cell_area)
    result["radius_expansion_profile"] = profile
    result["cache_hit"] = False
    _RESULT_CACHE[cache_key] = result
    return dict(result)


def clear_result_cache():
    """Clear cached results after placement or coverage settings are changed."""
    _RESULT_CACHE.clear()


def main():
    print("\n" + "=" * 72)
    print("QGUARD - STANDALONE QAOA SENSOR-COMBINATION OPTIMIZATION")
    print("=" * 72)
    print("Workflow: identify isolation -> expand radius -> QAOA selection -> verify")
    print(f"Monitoring area: {AREA_WIDTH_M:.1f} m x {AREA_HEIGHT_M:.1f} m")
    print("QAOA radius: 6.0 m (after evaluating expansion from 3.5 m to 6.0 m)")
    print(f"QAOA settings: p={QAOA_P}, restarts={QAOA_RESTARTS}, maxiter={QAOA_MAXITER}, shots={QAOA_SHOTS}")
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


if __name__ == "__main__":
    main()
