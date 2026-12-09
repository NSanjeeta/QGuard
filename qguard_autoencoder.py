from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. PROJECT FILES AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "qguard_fault_detection_status.csv"

RESULTS_FILE = PROCESSED_DIR / "qguard_autoencoder_results.csv"
SUMMARY_FILE = PROCESSED_DIR / "qguard_autoencoder_summary.csv"

EXPECTED_SENSOR_IDS = ["S1", "S2", "S3", "S4", "S5"]

VALIDATION_SIZE = 0.20
ANOMALY_THRESHOLD_PERCENTILE = 99.0

TRAINING_EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 0.001

RANDOM_SEED = 42


# ============================================================
# 2. AUTOENCODER MODEL
# ============================================================

class SensorAutoencoder(nn.Module):
    """Neural network that learns to reconstruct normal sensor patterns."""

    def __init__(self, input_size):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(input_size, 8),
            nn.ReLU(),

            nn.Linear(8, 3),
            nn.ReLU(),

            nn.Linear(3, 8),
            nn.ReLU(),

            nn.Linear(8, input_size)
        )

    def forward(self, values):
        return self.layers(values)


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stage 6 file not found: {INPUT_FILE}\n"
            "Run qguard_fault_detection.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "sensor_id",
        "cycle",
        "timestamp",
        "reading_value",
        "presence_state",
        "simulation_scenario",

        "any_fault_flag",
        "communication_degraded_flag",
        "communication_isolated_flag",
        "uart_interruption_flag",
        "backend_isolation_flag",
        "battery_fault_flag",
        "data_inconsistency_flag",
        "connectivity_unknown_flag",
        "data_unknown_flag",

        "uart_connection_status",
        "esp32_backend_status"
    ]

    missing_columns = sorted(
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.copy()

    df["sensor_id"] = (
        df["sensor_id"].astype("string").str.strip()
    )

    numeric_columns = [
        "cycle",
        "reading_value",
        "presence_state",
        "any_fault_flag",
        "communication_degraded_flag",
        "communication_isolated_flag",
        "uart_interruption_flag",
        "backend_isolation_flag",
        "battery_fault_flag",
        "data_inconsistency_flag",
        "connectivity_unknown_flag",
        "data_unknown_flag"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[numeric_columns].isna().any().any():
        raise ValueError(
            "Missing or invalid numeric values found in required columns."
        )

    if df["sensor_id"].isna().any():
        raise ValueError("Missing sensor IDs found.")

    if df.duplicated(["sensor_id", "cycle"]).any():
        raise ValueError(
            "Duplicate sensor-cycle records found."
        )

    if not df["presence_state"].isin([0, 1]).all():
        raise ValueError(
            "presence_state must contain only 0 or 1."
        )

    unexpected_sensors = sorted(
        set(df["sensor_id"]) - set(EXPECTED_SENSOR_IDS)
    )

    if unexpected_sensors:
        raise ValueError(
            f"Unexpected sensor IDs: {unexpected_sensors}"
        )

    df["cycle"] = df["cycle"].astype(int)

    df["simulation_scenario"] = (
        df["simulation_scenario"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["uart_connection_status"] = (
        df["uart_connection_status"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["esp32_backend_status"] = (
        df["esp32_backend_status"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df = df.sort_values(
        ["sensor_id", "cycle"],
        kind="stable"
    ).reset_index(drop=True)

    return df


# ============================================================
# 4. SELECT NORMAL TRAINING RECORDS
# ============================================================

def select_training_records(df):

    healthy_conditions = (

        df["simulation_scenario"].eq("NORMAL")

        & df["any_fault_flag"].eq(0)

        & df["communication_degraded_flag"].eq(0)

        & df["communication_isolated_flag"].eq(0)

        & df["uart_interruption_flag"].eq(0)

        & df["backend_isolation_flag"].eq(0)

        & df["battery_fault_flag"].eq(0)

        & df["data_inconsistency_flag"].eq(0)

        & df["connectivity_unknown_flag"].eq(0)

        & df["data_unknown_flag"].eq(0)

        & df["uart_connection_status"].eq("CONNECTED")

        & df["esp32_backend_status"].eq("CONNECTED")
    )

    training_rows = df.loc[
        healthy_conditions
    ].copy()

    # Retain records with valid model inputs.
    training_rows = training_rows[
        training_rows["sensor_id"].isin(EXPECTED_SENSOR_IDS)
        & training_rows["reading_value"].notna()
        & training_rows["presence_state"].isin([0, 1])
    ].copy()

    if len(training_rows) < 50:
        raise ValueError(
            f"Only {len(training_rows)} normal training records found. "
            "At least 50 are required."
        )

    if training_rows["presence_state"].nunique() < 2:
        raise ValueError(
            "Both presence states (0 and 1) are required."
        )

    if training_rows["presence_state"].value_counts().min() < 2:
        raise ValueError(
            "Not enough records in one presence class "
            "for stratified splitting."
        )

    return training_rows


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

def build_feature_matrix(df, scaler, fit_scaler=False):

    # Feature 1: Sensor reading
    reading = df[["reading_value"]].astype(float)

    if fit_scaler:
        reading_scaled = scaler.fit_transform(reading)
    else:
        reading_scaled = scaler.transform(reading)

    # Feature 2: Presence state
    presence = df[
        ["presence_state"]
    ].astype(float).to_numpy()

    # Features 3-7: Sensor identity
    sensor_identity = pd.get_dummies(
        pd.Categorical(
            df["sensor_id"],
            categories=EXPECTED_SENSOR_IDS
        ),
        dtype=float
    )

    sensor_identity.columns = [
        f"sensor_{sensor_id}"
        for sensor_id in EXPECTED_SENSOR_IDS
    ]

    # Combine all seven features
    features = np.concatenate(
        [
            reading_scaled,
            presence,
            sensor_identity.to_numpy(dtype=float)
        ],
        axis=1
    )

    return features


# ============================================================
# 6. TRAIN AND SCORE AUTOENCODER
# ============================================================

def run_autoencoder(df, training_rows):

    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    # Split normal records into training and validation datasets.
    train_indices, validation_indices = train_test_split(
        training_rows.index.to_numpy(),

        test_size=VALIDATION_SIZE,

        random_state=RANDOM_SEED,

        stratify=training_rows["presence_state"].to_numpy()
    )

    train_rows = df.loc[train_indices].copy()

    validation_rows = df.loc[
        validation_indices
    ].copy()

    # Fit scaler only on training records.
    scaler = StandardScaler()

    train_features = build_feature_matrix(
        train_rows,
        scaler,
        fit_scaler=True
    )

    validation_features = build_feature_matrix(
        validation_rows,
        scaler,
        fit_scaler=False
    )

    # Score every record in the dataset.
    all_features = build_feature_matrix(
        df,
        scaler,
        fit_scaler=False
    )

    train_tensor = torch.tensor(
        train_features,
        dtype=torch.float32
    )

    validation_tensor = torch.tensor(
        validation_features,
        dtype=torch.float32
    )

    all_tensor = torch.tensor(
        all_features,
        dtype=torch.float32
    )

    # Create batches for training.
    dataset = TensorDataset(train_tensor)

    generator = torch.Generator().manual_seed(
        RANDOM_SEED
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    # Initialize Autoencoder.
    model = SensorAutoencoder(
        input_size=train_features.shape[1]
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.MSELoss()

    # Train the model.
    model.train()

    for epoch in range(TRAINING_EPOCHS):

        for (batch,) in loader:

            optimizer.zero_grad()

            reconstructed = model(batch)

            loss = loss_function(
                reconstructed,
                batch
            )

            loss.backward()

            optimizer.step()

    # Calculate reconstruction errors.
    model.eval()

    with torch.no_grad():

        validation_errors = (
            (model(validation_tensor) - validation_tensor) ** 2
        ).mean(dim=1).cpu().numpy()

        all_errors = (
            (model(all_tensor) - all_tensor) ** 2
        ).mean(dim=1).cpu().numpy()

    # Calculate threshold using validation errors.
    threshold = float(
        np.percentile(
            validation_errors,
            ANOMALY_THRESHOLD_PERCENTILE
        )
    )

    return (
        all_errors,
        threshold,
        len(train_rows),
        len(validation_rows)
    )


# ============================================================
# 7. GENERATE RESULTS AND SUMMARY
# ============================================================

def create_reports(
    df,
    training_rows,
    anomaly_scores,
    threshold
):

    results = df.copy()

    results["candidate_normal_training_record"] = (
        results.index.isin(training_rows.index)
    )

    results["anomaly_score"] = anomaly_scores

    results["anomaly_threshold"] = threshold

    results["anomaly_flag"] = (
        results["anomaly_score"] > threshold
    ).astype(int)

    results["anomaly_status"] = np.where(
        results["anomaly_flag"].eq(1),
        "ANOMALY_REVIEW",
        "WITHIN_LEARNED_PATTERN"
    )

    # Sensor-wise summary.
    summary = (
        results.groupby(
            "sensor_id",
            as_index=False
        )
        .agg(
            records_analysed=("cycle", "count"),

            candidate_normal_records=(
                "candidate_normal_training_record",
                "sum"
            ),

            anomaly_records=(
                "anomaly_flag",
                "sum"
            ),

            mean_anomaly_score=(
                "anomaly_score",
                "mean"
            ),

            maximum_anomaly_score=(
                "anomaly_score",
                "max"
            )
        )
    )

    summary["anomaly_percent"] = (
        100
        * summary["anomaly_records"]
        / summary["records_analysed"]
    ).round(2)

    return results, summary


# ============================================================
# 8. MAIN FUNCTION
# ============================================================

def main():

    try:

        print("\nQGUARD AUTOENCODER ANOMALY DETECTION")
        print("=" * 60)

        # Load Stage 6 results.
        df = load_data()

        print(f"Total input records: {len(df)}")

        # Select normal training records.
        training_rows = select_training_records(df)

        print(
            f"Candidate normal records: {len(training_rows)}"
        )

        # Train and score.
        (
            anomaly_scores,
            threshold,
            train_count,
            validation_count
        ) = run_autoencoder(
            df,
            training_rows
        )

        # Generate output reports.
        results, summary = create_reports(
            df,
            training_rows,
            anomaly_scores,
            threshold
        )

        # Save results.
        PROCESSED_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        results.to_csv(
            RESULTS_FILE,
            index=False
        )

        summary.to_csv(
            SUMMARY_FILE,
            index=False
        )

        # Display results.
        print("\nTRAINING DETAILS")
        print("-" * 60)

        print(f"Training records: {train_count}")

        print(f"Validation records: {validation_count}")

        print(f"Training epochs: {TRAINING_EPOCHS}")

        print(
            "Model features: reading_value, presence_state, "
            "sensor identity"
        )

        print(
            "Threshold percentile: "
            f"{ANOMALY_THRESHOLD_PERCENTILE}"
        )

        print(
            f"Calculated threshold: {threshold:.6f}"
        )

        print("\nANOMALY SUMMARY BY SENSOR")
        print("-" * 60)

        print(
            summary.to_string(index=False)
        )

        print("\nOUTPUT FILES")
        print("-" * 60)

        print(RESULTS_FILE)

        print(SUMMARY_FILE)

        print(
            "\nIMPORTANT:"
            "\nAn anomaly flag indicates unusual sensor behaviour."
            "\nIt does not prove physical sensor failure."
            "\nStage 6 remains responsible for communication "
            "and fault diagnosis."
        )

        print(
            "\nDATASET LIMITATION:"
            "\nS4 has no eligible normal presence=1 training examples."
            "\nIts presence behaviour cannot be learned reliably "
            "from the current dataset."
        )

        print(
            "\nSTAGE 8 AUTOENCODER PROCESS COMPLETED."
        )

    except Exception as error:

        print(f"\nERROR: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()