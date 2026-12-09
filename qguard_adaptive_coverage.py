"""
QGuard Stage 10
Classical adaptive sensor coverage analysis

Input:
    data/processed/qguard_sensor_trust_status.csv

Outputs:
    data/processed/qguard_adaptive_coverage_by_cycle.csv
    data/processed/qguard_sensor_combination_results.csv
    data/processed/qguard_isolated_sensor_compensation.csv
    data/processed/qguard_adaptive_coverage_summary.csv
    data/processed/qguard_isolated_sensor_combination_analysis.csv
    data/processed/qguard_best_isolated_sensor_combinations.csv

Important modelling note:
- The 3.5 m to 6.0 m radius range is a SIMULATION assumption.
- It does not mean the physical sensor can actually detect at 6.0 m.
- Quantum optimization is run separately by qguard_qaoa_optimizer.py.
"""

from pathlib import Path
from itertools import combinations
import math
import pandas as pd
import numpy as np



# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "qguard_sensor_trust_status.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AREA_WIDTH_M = 22.0
AREA_HEIGHT_M = 22.0
GRID_RESOLUTION_M = 0.10

NORMAL_RADIUS_M = 3.5
MAX_RADIUS_M = 6.0
RADIUS_STEP_M = 0.5

SENSOR_COORDINATES = {
    "S1": (15.449747468305834, 15.449747468305834),
    "S2": (15.449747468305834, 5.550252531694167),
    "S3": (10.5, 10.5),
    "S4": (5.550252531694168, 15.449747468305834),
    "S5": (5.550252531694168, 5.550252531694167),
}

SENSOR_ORDER = ["S1", "S2", "S3", "S4", "S5"]

# Use the Stage 9 trusted-data decision as the authority.
# This includes S5 when it is in MONITOR, provided trusted_data_available=1.
REQUIRED_COLUMNS = [
    "sensor_id",
    "cycle",
    "trusted_data_available",
    "software_isolated_flag",
    "data_unavailable_flag",
]

# ------------------------------------------------------------
# 2. VALIDATE AND LOAD STAGE 9 DATA
# ------------------------------------------------------------

def load_stage9_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stage 9 input file not found:\n{INPUT_FILE}\n\n"
            "Place qguard_sensor_trust_status.csv inside "
            "data/processed/ and run this script from the QGuard project."
        )

    data = pd.read_csv(INPUT_FILE)

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "The Stage 9 CSV is missing required columns: "
            + ", ".join(missing)
        )

    data["sensor_id"] = data["sensor_id"].astype(str).str.strip().str.upper()
    data["cycle"] = pd.to_numeric(data["cycle"], errors="raise").astype(int)

    for column in [
        "trusted_data_available",
        "software_isolated_flag",
        "data_unavailable_flag",
    ]:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0).astype(int)

    unknown_sensors = sorted(set(data["sensor_id"]) - set(SENSOR_ORDER))
    if unknown_sensors:
        raise ValueError(f"Unexpected sensor IDs found: {unknown_sensors}")

    duplicate_rows = data.duplicated(subset=["sensor_id", "cycle"])
    if duplicate_rows.any():
        raise ValueError(
            "Duplicate sensor_id/cycle records found in Stage 9 input. "
            "Each sensor must have one record per cycle."
        )

    return data


# ------------------------------------------------------------
# 3. CREATE THE 22 m x 22 m COVERAGE GRID
# ------------------------------------------------------------

def create_grid():
    # Cell-centre coordinates avoid counting points on grid boundaries twice.
    x_values = np.arange(
        GRID_RESOLUTION_M / 2,
        AREA_WIDTH_M,
        GRID_RESOLUTION_M,
    )
    y_values = np.arange(
        GRID_RESOLUTION_M / 2,
        AREA_HEIGHT_M,
        GRID_RESOLUTION_M,
    )

    xx, yy = np.meshgrid(x_values, y_values)
    points_x = xx.ravel()
    points_y = yy.ravel()

    cell_area = GRID_RESOLUTION_M * GRID_RESOLUTION_M
    total_area = AREA_WIDTH_M * AREA_HEIGHT_M

    return points_x, points_y, cell_area, total_area


# ------------------------------------------------------------
# 4. PRECOMPUTE EACH SENSOR'S COVERAGE AT EACH RADIUS
# ------------------------------------------------------------

def build_radius_values():
    count = int(round((MAX_RADIUS_M - NORMAL_RADIUS_M) / RADIUS_STEP_M))
    values = [
        NORMAL_RADIUS_M + index * RADIUS_STEP_M
        for index in range(count + 1)
    ]
    return [round(value, 2) for value in values]


def precompute_sensor_masks(points_x, points_y, radius_values):
    masks = {}

    for sensor_id, (sensor_x, sensor_y) in SENSOR_COORDINATES.items():
        distance_squared = (
            (points_x - sensor_x) ** 2
            + (points_y - sensor_y) ** 2
        )

        for radius in radius_values:
            masks[(sensor_id, radius)] = (
                distance_squared <= radius ** 2
            )

    return masks


# ------------------------------------------------------------
# 5. COVERAGE CALCULATION HELPERS
# ------------------------------------------------------------

def union_mask(sensor_ids, radius_by_sensor, sensor_masks, number_of_cells):
    if not sensor_ids:
        return np.zeros(number_of_cells, dtype=bool)

    combined = np.zeros(number_of_cells, dtype=bool)

    for sensor_id in sensor_ids:
        radius = radius_by_sensor[sensor_id]
        combined |= sensor_masks[(sensor_id, radius)]

    return combined


def area_from_mask(mask, cell_area):
    return float(np.count_nonzero(mask) * cell_area)


def sensor_subset_list(available_sensors):
    subsets = []
    for subset_size in range(len(available_sensors) + 1):
        subsets.extend(combinations(available_sensors, subset_size))
    return subsets


# ------------------------------------------------------------
# 6. EVALUATE ALL SENSOR COMBINATIONS
# ------------------------------------------------------------

def evaluate_combinations(
    cycle,
    available_sensors,
    sensor_masks,
    number_of_cells,
    cell_area,
    total_area,
):
    rows = []
    subsets = sensor_subset_list(available_sensors)

    for radius in [NORMAL_RADIUS_M, MAX_RADIUS_M]:
        radius_by_sensor = {
            sensor_id: radius for sensor_id in available_sensors
        }

        for subset in subsets:
            subset = list(subset)
            combined = union_mask(
                subset,
                radius_by_sensor,
                sensor_masks,
                number_of_cells,
            )
            covered_area = area_from_mask(combined, cell_area)

            rows.append({
                "cycle": cycle,
                "radius_setting_m": radius,
                "selected_sensor_combination": (
                    "+".join(subset) if subset else "NONE"
                ),
                "selected_sensor_count": len(subset),
                "available_sensor_count": len(available_sensors),
                "covered_area_m2": covered_area,
                "uncovered_area_m2": total_area - covered_area,
                "coverage_percent": covered_area / total_area * 100.0,
            })

    return rows


# ------------------------------------------------------------
# 7. EVALUATE RADIUS EXPANSION SCENARIOS
# ------------------------------------------------------------

def evaluate_radius_scenarios(
    available_sensors,
    sensor_masks,
    number_of_cells,
    cell_area,
):
    if not available_sensors:
        empty = np.zeros(number_of_cells, dtype=bool)
        return {
            "normal_mask": empty,
            "all_max_mask": empty,
            "best_single_sensor": "NONE",
            "best_single_mask": empty,
            "best_single_radius_gain_m2": 0.0,
            "normal_area_m2": 0.0,
            "all_max_area_m2": 0.0,
        }

    normal_radii = {
        sensor_id: NORMAL_RADIUS_M for sensor_id in available_sensors
    }
    max_radii = {
        sensor_id: MAX_RADIUS_M for sensor_id in available_sensors
    }

    normal_mask = union_mask(
        available_sensors, normal_radii, sensor_masks, number_of_cells
    )
    all_max_mask = union_mask(
        available_sensors, max_radii, sensor_masks, number_of_cells
    )

    normal_area = area_from_mask(normal_mask, cell_area)
    all_max_area = area_from_mask(all_max_mask, cell_area)

    best_single_sensor = "NONE"
    best_single_mask = normal_mask
    best_single_gain = 0.0

    for sensor_to_expand in available_sensors:
        radii = dict(normal_radii)
        radii[sensor_to_expand] = MAX_RADIUS_M

        candidate_mask = union_mask(
            available_sensors, radii, sensor_masks, number_of_cells
        )
        candidate_area = area_from_mask(candidate_mask, cell_area)
        gain = candidate_area - normal_area

        if gain > best_single_gain:
            best_single_gain = gain
            best_single_sensor = sensor_to_expand
            best_single_mask = candidate_mask

    return {
        "normal_mask": normal_mask,
        "all_max_mask": all_max_mask,
        "best_single_sensor": best_single_sensor,
        "best_single_mask": best_single_mask,
        "best_single_radius_gain_m2": best_single_gain,
        "normal_area_m2": normal_area,
        "all_max_area_m2": all_max_area,
    }


# ------------------------------------------------------------
# 8. MEASURE COMPENSATION FOR EACH ISOLATED SENSOR
# ------------------------------------------------------------

def evaluate_isolated_sensor_compensation(
    cycle,
    all_sensor_ids,
    available_sensors,
    sensor_masks,
    number_of_cells,
    cell_area,
):
    rows = []
    isolated_sensors = [
        sensor_id
        for sensor_id in all_sensor_ids
        if sensor_id not in available_sensors
    ]

    for isolated_sensor in isolated_sensors:
        isolated_footprint = sensor_masks[
            (isolated_sensor, NORMAL_RADIUS_M)
        ]
        footprint_area = area_from_mask(isolated_footprint, cell_area)

        remaining = [
            sensor_id
            for sensor_id in available_sensors
            if sensor_id != isolated_sensor
        ]

        normal_radii = {
            sensor_id: NORMAL_RADIUS_M for sensor_id in remaining
        }
        max_radii = {
            sensor_id: MAX_RADIUS_M for sensor_id in remaining
        }

        remaining_normal_mask = union_mask(
            remaining, normal_radii, sensor_masks, number_of_cells
        )
        remaining_max_mask = union_mask(
            remaining, max_radii, sensor_masks, number_of_cells
        )

        compensated_normal = (
            isolated_footprint & remaining_normal_mask
        )
        compensated_max = (
            isolated_footprint & remaining_max_mask
        )

        compensated_normal_area = area_from_mask(
            compensated_normal, cell_area
        )
        compensated_max_area = area_from_mask(
            compensated_max, cell_area
        )

        rows.append({
            "cycle": cycle,
            "isolated_sensor": isolated_sensor,
            "remaining_trusted_sensors": (
                "+".join(remaining) if remaining else "NONE"
            ),
            "isolated_sensor_original_footprint_m2": footprint_area,
            "compensated_at_3_5m_m2": compensated_normal_area,
            "uncompensated_at_3_5m_m2": max(
                0.0, footprint_area - compensated_normal_area
            ),
            "compensation_percent_at_3_5m": (
                compensated_normal_area / footprint_area * 100.0
                if footprint_area > 0 else 0.0
            ),
            "compensated_at_6m_m2": compensated_max_area,
            "uncompensated_at_6m_m2": max(
                0.0, footprint_area - compensated_max_area
            ),
            "compensation_percent_at_6m": (
                compensated_max_area / footprint_area * 100.0
                if footprint_area > 0 else 0.0
            ),
        })

    return rows




# ------------------------------------------------------------
# 9. TEST EVERY REMAINING-SENSOR COMBINATION FOR AN ISOLATED SENSOR
# ------------------------------------------------------------

def evaluate_isolated_sensor_combinations(
    cycle,
    all_sensor_ids,
    available_sensors,
    sensor_masks,
    number_of_cells,
    cell_area,
):
    """
    For each unavailable sensor, test every non-empty subset of the
    currently trusted remaining sensors.

    The score is the area of the isolated sensor's ORIGINAL 3.5 m
    footprint that the selected subset covers. Results are calculated
    at both 3.5 m and 6.0 m assumed radii.

    This is exhaustive classical enumeration, not QAOA.
    """
    rows = []

    isolated_sensors = [
        sensor_id for sensor_id in all_sensor_ids
        if sensor_id not in available_sensors
    ]

    for isolated_sensor in isolated_sensors:
        isolated_footprint = sensor_masks[
            (isolated_sensor, NORMAL_RADIUS_M)
        ]
        footprint_area = area_from_mask(isolated_footprint, cell_area)

        remaining_available = [
            sensor_id for sensor_id in available_sensors
            if sensor_id != isolated_sensor
        ]

        # Only combinations of sensors that are currently trusted
        # and available can be evaluated.
        for subset_size in range(1, len(remaining_available) + 1):
            for subset_tuple in combinations(remaining_available, subset_size):
                subset = list(subset_tuple)

                for radius in [NORMAL_RADIUS_M, MAX_RADIUS_M]:
                    radii = {sensor_id: radius for sensor_id in subset}
                    subset_mask = union_mask(
                        subset,
                        radii,
                        sensor_masks,
                        number_of_cells,
                    )

                    compensated_mask = isolated_footprint & subset_mask
                    compensated_area = area_from_mask(
                        compensated_mask, cell_area
                    )
                    uncompensated_area = max(
                        0.0, footprint_area - compensated_area
                    )

                    rows.append({
                        "cycle": int(cycle),
                        "isolated_sensor": isolated_sensor,
                        "selected_remaining_sensor_combination": "+".join(subset),
                        "selected_sensor_count": len(subset),
                        "radius_setting_m": radius,
                        "isolated_sensor_original_footprint_m2": footprint_area,
                        "compensated_footprint_m2": compensated_area,
                        "uncompensated_footprint_m2": uncompensated_area,
                        "compensation_percent": (
                            compensated_area / footprint_area * 100.0
                            if footprint_area > 0 else 0.0
                        ),
                    })

    return rows



# ------------------------------------------------------------
# 9. MAIN STAGE 10 PROCESSING
# ------------------------------------------------------------


def main():
    print("\n" + "=" * 66)
    print("QGUARD STAGE 10")
    print("CLASSICAL ADAPTIVE SENSOR COVERAGE AND COMBINATION ANALYSIS")
    print("=" * 66)

    data = load_stage9_data()

    points_x, points_y, cell_area, total_area = create_grid()
    number_of_cells = len(points_x)
    radius_values = build_radius_values()

    sensor_masks = precompute_sensor_masks(
        points_x, points_y, radius_values
    )

    # Verify that all expected cycles contain exactly five sensor records.
    cycle_counts = data.groupby("cycle")["sensor_id"].nunique()
    invalid_cycles = cycle_counts[cycle_counts != len(SENSOR_ORDER)]
    if not invalid_cycles.empty:
        raise ValueError(
            "Every cycle must contain exactly one record for each of S1-S5. "
            f"Invalid cycles: {invalid_cycles.to_dict()}"
        )

    cycle_rows = []
    combination_rows = []
    compensation_rows = []
    isolated_combination_rows = []

    print(f"Input records: {len(data)}")
    print(f"Cycles: {data['cycle'].nunique()}")
    print(f"Grid cells: {number_of_cells}")
    print(f"Grid resolution: {GRID_RESOLUTION_M:.2f} m")
    print(f"Radius options: {radius_values}")
    print(f"Total monitoring area: {total_area:.2f} m2")
    print("\nProcessing cycles...")

    for cycle, cycle_data in data.groupby("cycle", sort=True):
        cycle_data = cycle_data.set_index("sensor_id")

        available_sensors = []
        unavailable_sensors = []

        for sensor_id in SENSOR_ORDER:
            row = cycle_data.loc[sensor_id]

            is_available = (
                int(row["trusted_data_available"]) == 1
                and int(row["software_isolated_flag"]) == 0
                and int(row["data_unavailable_flag"]) == 0
            )

            if is_available:
                available_sensors.append(sensor_id)
            else:
                unavailable_sensors.append(sensor_id)

        scenario = evaluate_radius_scenarios(
            available_sensors,
            sensor_masks,
            number_of_cells,
            cell_area,
        )

        normal_mask = scenario["normal_mask"]
        all_max_mask = scenario["all_max_mask"]
        best_single_mask = scenario["best_single_mask"]

        normal_area = scenario["normal_area_m2"]
        all_max_area = scenario["all_max_area_m2"]
        best_single_area = area_from_mask(best_single_mask, cell_area)

        # The maximum-radius result is the unconstrained maximum under
        # the current monotonic-radius simulation assumption.
        cycle_rows.append({
            "cycle": int(cycle),
            "trusted_available_sensors": (
                "+".join(available_sensors)
                if available_sensors else "NONE"
            ),
            "unavailable_or_isolated_sensors": (
                "+".join(unavailable_sensors)
                if unavailable_sensors else "NONE"
            ),
            "trusted_sensor_count": len(available_sensors),
            "unavailable_sensor_count": len(unavailable_sensors),
            "coverage_all_available_at_3_5m_m2": normal_area,
            "coverage_all_available_at_3_5m_percent": (
                normal_area / total_area * 100.0
            ),
            "uncovered_area_at_3_5m_m2": total_area - normal_area,
            "coverage_best_single_expansion_m2": best_single_area,
            "best_single_sensor_to_expand": scenario["best_single_sensor"],
            "best_single_expansion_gain_m2": (
                scenario["best_single_radius_gain_m2"]
            ),
            "coverage_all_available_at_6m_m2": all_max_area,
            "coverage_all_available_at_6m_percent": (
                all_max_area / total_area * 100.0
            ),
            "uncovered_area_at_6m_m2": total_area - all_max_area,
            "coverage_gain_from_3_5m_to_6m_m2": (
                all_max_area - normal_area
            ),
            "uncovered_area_reduction_m2": (
                normal_area - all_max_area
            ),
            "grid_resolution_m": GRID_RESOLUTION_M,
        })

        combination_rows.extend(
            evaluate_combinations(
                int(cycle),
                available_sensors,
                sensor_masks,
                number_of_cells,
                cell_area,
                total_area,
            )
        )

        compensation_rows.extend(
            evaluate_isolated_sensor_compensation(
                int(cycle),
                SENSOR_ORDER,
                available_sensors,
                sensor_masks,
                number_of_cells,
                cell_area,
            )
        )

        # NEW: evaluate every possible non-empty combination of the
        # remaining trusted sensors for each unavailable sensor.
        isolated_combination_rows.extend(
            evaluate_isolated_sensor_combinations(
                int(cycle),
                SENSOR_ORDER,
                available_sensors,
                sensor_masks,
                number_of_cells,
                cell_area,
            )
        )


    cycle_results = pd.DataFrame(cycle_rows)
    combination_results = pd.DataFrame(combination_rows)
    compensation_results = pd.DataFrame(compensation_rows)
    isolated_combination_results = pd.DataFrame(isolated_combination_rows)

    # Rank each cycle's combinations by covered area.
    if not combination_results.empty:
        combination_results["combination_rank_within_cycle_and_radius"] = (
            combination_results.groupby(
                ["cycle", "radius_setting_m"]
            )["covered_area_m2"]
            .rank(method="dense", ascending=False)
            .astype(int)
        )
        combination_results = combination_results.sort_values(
            ["cycle", "radius_setting_m", "combination_rank_within_cycle_and_radius",
             "selected_sensor_combination"]
        )

    # Rank combinations separately for each isolated sensor, cycle and radius.
    if not isolated_combination_results.empty:
        isolated_combination_results[
            "combination_rank_for_isolated_footprint"
        ] = (
            isolated_combination_results.groupby(
                ["cycle", "isolated_sensor", "radius_setting_m"]
            )["compensated_footprint_m2"]
            .rank(method="dense", ascending=False)
            .astype(int)
        )

        isolated_combination_results = isolated_combination_results.sort_values(
            [
                "cycle",
                "isolated_sensor",
                "radius_setting_m",
                "combination_rank_for_isolated_footprint",
                "selected_remaining_sensor_combination",
            ]
        )

        best_isolated_combinations = (
            isolated_combination_results[
                isolated_combination_results[
                    "combination_rank_for_isolated_footprint"
                ] == 1
            ].copy()
        )
    else:
        best_isolated_combinations = pd.DataFrame()

    # Overall summary.
    summary_rows = [
        {
            "metric": "monitoring_area_m2",
            "value": total_area,
        },
        {
            "metric": "grid_resolution_m",
            "value": GRID_RESOLUTION_M,
        },
        {
            "metric": "number_of_cycles",
            "value": int(cycle_results["cycle"].nunique()),
        },
        {
            "metric": "mean_trusted_coverage_at_3_5m_m2",
            "value": float(
                cycle_results["coverage_all_available_at_3_5m_m2"].mean()
            ),
        },
        {
            "metric": "mean_trusted_coverage_at_6m_m2",
            "value": float(
                cycle_results["coverage_all_available_at_6m_m2"].mean()
            ),
        },
        {
            "metric": "mean_coverage_gain_from_radius_expansion_m2",
            "value": float(
                cycle_results["coverage_gain_from_3_5m_to_6m_m2"].mean()
            ),
        },
        {
            "metric": "mean_uncovered_area_at_3_5m_m2",
            "value": float(
                cycle_results["uncovered_area_at_3_5m_m2"].mean()
            ),
        },
        {
            "metric": "mean_uncovered_area_at_6m_m2",
            "value": float(
                cycle_results["uncovered_area_at_6m_m2"].mean()
            ),
        },
        {
            "metric": "cycles_with_at_least_one_unavailable_sensor",
            "value": int(
                (cycle_results["unavailable_sensor_count"] > 0).sum()
            ),
        },
        {
            "metric": "cycles_with_multiple_unavailable_sensors",
            "value": int(
                (cycle_results["unavailable_sensor_count"] > 1).sum()
            ),
        },
        {
            "metric": "total_sensor_isolation_compensation_records",
            "value": int(len(compensation_results)),
        },
    ]

    summary = pd.DataFrame(summary_rows)

    # Save outputs.
    cycle_output = OUTPUT_DIR / "qguard_adaptive_coverage_by_cycle.csv"
    combination_output = OUTPUT_DIR / "qguard_sensor_combination_results.csv"
    compensation_output = OUTPUT_DIR / "qguard_isolated_sensor_compensation.csv"
    summary_output = OUTPUT_DIR / "qguard_adaptive_coverage_summary.csv"
    isolated_combination_output = (
        OUTPUT_DIR / "qguard_isolated_sensor_combination_analysis.csv"
    )
    best_isolated_combination_output = (
        OUTPUT_DIR / "qguard_best_isolated_sensor_combinations.csv"
    )

    cycle_results.to_csv(cycle_output, index=False)
    combination_results.to_csv(combination_output, index=False)
    compensation_results.to_csv(compensation_output, index=False)
    isolated_combination_results.to_csv(
        isolated_combination_output, index=False
    )
    best_isolated_combinations.to_csv(
        best_isolated_combination_output, index=False
    )
    summary.to_csv(summary_output, index=False)

    # Print concise results.
    print("\nSTAGE 10 SUMMARY")
    print("-" * 66)
    print(summary.to_string(index=False))

    print("\nSELECTED CYCLE CHECKS")
    print("-" * 66)
    selected_cycles = sorted(
        set([1, 41, 42, 43, 44, 61, 62, 63, 64, 65,
             121, 122, 123, 124, 125, 126, 127,
             161, 163, 185, 191, 192, 200])
        & set(cycle_results["cycle"].tolist())
    )

    display_columns = [
        "cycle",
        "trusted_available_sensors",
        "unavailable_or_isolated_sensors",
        "coverage_all_available_at_3_5m_m2",
        "coverage_all_available_at_6m_m2",
        "uncovered_area_at_6m_m2",
    ]

    if selected_cycles:
        print(
            cycle_results[
                cycle_results["cycle"].isin(selected_cycles)
            ][display_columns].to_string(index=False)
        )


    print("\nOUTPUT FILES")
    print("-" * 66)
    print(cycle_output)
    print(combination_output)
    print(compensation_output)
    print(summary_output)
    print(isolated_combination_output)
    print(best_isolated_combination_output)

    print("\nIMPORTANT OPTIMIZATION NOTE")
    print("-" * 66)
    print(
        "With no radius cost or other limiting constraint, and assuming "
        "coverage only increases as radius increases, the maximum-coverage "
        "configuration is all trusted/available sensors at 6.0 m."
    )
    print(
        "qguard_sensor_combination_results.csv evaluates all subsets of "
        "currently available sensors for total-area coverage."
    )
    print(
        "qguard_isolated_sensor_combination_analysis.csv tests every "
        "non-empty combination of remaining trusted sensors against each "
        "isolated sensor's original 3.5 m footprint. The best-ranked "
        "combinations are also saved separately."
    )
    print(
        "Quantum sensor-combination optimization is a separate run. Execute "
        "qguard_qaoa_optimizer.py after Stage 10 to run QAOA independently."
    )

    print("\nSTAGE 10 ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
