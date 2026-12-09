import os
import pandas as pd


# ============================================================
# QGUARD STAGE 9
# DYNAMIC SENSOR TRUST AND SOFTWARE ISOLATION
# ============================================================

INPUT_FILE = os.path.join(
    "data",
    "processed",
    "qguard_autoencoder_results.csv"
)

OUTPUT_DIR = os.path.join("data", "processed")

STATUS_FILE = os.path.join(
    OUTPUT_DIR,
    "qguard_sensor_trust_status.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "qguard_sensor_trust_summary.csv"
)

EVENT_FILE = os.path.join(
    OUTPUT_DIR,
    "qguard_sensor_event_history.csv"
)

ISOLATION_FILE = os.path.join(
    OUTPUT_DIR,
    "qguard_software_isolation_events.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_SENSORS = ["S1", "S2", "S3", "S4", "S5"]

ABNORMAL_CONFIRMATION_CYCLES = 3

RECOVERY_REQUIRED_CYCLES = 3


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def flag_value(value):

    if pd.isna(value):
        return False

    if isinstance(value, str):
        return value.strip().lower() in [
            "1", "true", "yes"
        ]

    return bool(value)


def add_event(
    events,
    sensor,
    cycle,
    event_type,
    reason,
    details=""
):

    events.append({

        "sensor_id": sensor,

        "cycle": int(cycle),

        "event_type": event_type,

        "reason": reason,

        "details": details

    })


# ============================================================
# LOAD INPUT DATA
# ============================================================

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        f"Stage 8 input file not found: {INPUT_FILE}"
    )


df = pd.read_csv(INPUT_FILE)

print("\n")
print("=" * 70)
print("QGUARD STAGE 9")
print("DYNAMIC SENSOR TRUST AND SOFTWARE ISOLATION")
print("=" * 70)

print("Input records:", len(df))


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [

    "sensor_id",
    "cycle",

    "communication_status",

    "uart_connection_status",

    "esp32_backend_status",

    "battery_status",

    "communication_degraded_flag",

    "communication_isolated_flag",

    "uart_interruption_flag",

    "backend_isolation_flag",

    "backend_suspected_isolation_flag",

    "backend_interruption_flag",

    "connectivity_unknown_flag",

    "battery_fault_flag",

    "battery_unknown_flag",

    "data_inconsistency_flag",

    "data_unknown_flag",

    "anomaly_score",

    "anomaly_threshold",

    "anomaly_flag",

    "anomaly_status"

]


missing_columns = [

    col for col in required_columns
    if col not in df.columns

]


if missing_columns:

    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# VALIDATE SENSOR DATA
# ============================================================

df["sensor_id"] = df["sensor_id"].astype(str)

df["cycle"] = pd.to_numeric(
    df["cycle"],
    errors="raise"
)

if df.duplicated(["sensor_id", "cycle"]).any():

    raise ValueError(
        "Duplicate sensor-cycle records found."
    )


actual_sensors = sorted(df["sensor_id"].unique())

if actual_sensors != EXPECTED_SENSORS:

    raise ValueError(
        f"Expected {EXPECTED_SENSORS}, "
        f"but found {actual_sensors}"
    )


df = df.sort_values(
    ["sensor_id", "cycle"]
).reset_index(drop=True)


# ============================================================
# OUTPUT STORAGE
# ============================================================

status_records = []

event_history = []

isolation_events = []


# ============================================================
# PROCESS EACH SENSOR
# ============================================================

for sensor in EXPECTED_SENSORS:

    sensor_df = df[
        df["sensor_id"] == sensor
    ].sort_values("cycle")


    # --------------------------------------------------------
    # SENSOR STATE VARIABLES
    # --------------------------------------------------------

    software_isolated = False

    isolation_start_cycle = None

    isolation_reason = None

    abnormal_streak = 0

    recovery_streak = 0

    previous_backend = None

    previous_uart = None

    previous_isolation = False


    print(f"\nProcessing {sensor}...")


    # ========================================================
    # PROCESS EACH CYCLE
    # ========================================================

    for _, row in sensor_df.iterrows():

        cycle = int(row["cycle"])


        # ----------------------------------------------------
        # 1. READ DIAGNOSTIC FLAGS
        # ----------------------------------------------------

        anomaly = flag_value(
            row["anomaly_flag"]
        )

        data_inconsistent = flag_value(
            row["data_inconsistency_flag"]
        )

        data_unknown = flag_value(
            row["data_unknown_flag"]
        )

        communication_degraded = flag_value(
            row["communication_degraded_flag"]
        )

        communication_isolated = flag_value(
            row["communication_isolated_flag"]
        )

        uart_interruption = flag_value(
            row["uart_interruption_flag"]
        )

        backend_isolation = flag_value(
            row["backend_isolation_flag"]
        )

        backend_suspected = flag_value(
            row["backend_suspected_isolation_flag"]
        )

        backend_interruption = flag_value(
            row["backend_interruption_flag"]
        )

        connectivity_unknown = flag_value(
            row["connectivity_unknown_flag"]
        )

        battery_fault = flag_value(
            row["battery_fault_flag"]
        )

        battery_unknown = flag_value(
            row["battery_unknown_flag"]
        )


        # ----------------------------------------------------
        # 2. READ CONNECTION STATES
        # ----------------------------------------------------

        communication_status = str(
            row["communication_status"]
        ).strip().upper()

        uart_status = str(
            row["uart_connection_status"]
        ).strip().upper()

        backend_status = str(
            row["esp32_backend_status"]
        ).strip().upper()

        battery_status = str(
            row["battery_status"]
        ).strip().upper()


        # ----------------------------------------------------
        # 3. BACKEND CONNECTION EVENTS
        # ----------------------------------------------------

        if previous_backend is not None:

            if backend_status != previous_backend:

                if backend_status == "ISOLATED":

                    add_event(
                        event_history,
                        sensor,
                        cycle,
                        "BACKEND_DISCONNECTED",
                        "Confirmed backend isolation"
                    )

                elif backend_status == "SUSPECTED_ISOLATION":

                    add_event(
                        event_history,
                        sensor,
                        cycle,
                        "BACKEND_SUSPECTED_ISOLATION",
                        "Backend isolation suspected"
                    )

                elif backend_status == "TEMPORARY_INTERRUPTION":

                    add_event(
                        event_history,
                        sensor,
                        cycle,
                        "BACKEND_INTERRUPTION",
                        "Temporary backend interruption"
                    )

                elif backend_status == "RECOVERING":

                    add_event(
                        event_history,
                        sensor,
                        cycle,
                        "BACKEND_RECOVERY_STARTED",
                        "Backend recovery started"
                    )

                elif backend_status == "CONNECTED":

                    if previous_backend in [
                        "ISOLATED",
                        "SUSPECTED_ISOLATION",
                        "TEMPORARY_INTERRUPTION",
                        "RECOVERING"
                    ]:

                        add_event(
                            event_history,
                            sensor,
                            cycle,
                            "BACKEND_RECONNECTED",
                            "Backend connection restored"
                        )


        # ----------------------------------------------------
        # 4. UART CONNECTION EVENTS
        # ----------------------------------------------------

        if previous_uart is not None:

            if uart_status != previous_uart:

                if uart_status == "NO_VALID_DATA":

                    add_event(
                        event_history,
                        sensor,
                        cycle,
                        "UART_INTERRUPTION_STARTED",
                        "UART has no valid data"
                    )

                elif uart_status == "RECOVERING":

                    add_event(
                        event_history,
                        sensor,
                        cycle,
                        "UART_RECOVERY_STARTED",
                        "UART recovery started"
                    )

                elif uart_status == "CONNECTED":

                    if previous_uart in [
                        "NO_VALID_DATA",
                        "RECOVERING"
                    ]:

                        add_event(
                            event_history,
                            sensor,
                            cycle,
                            "UART_RECONNECTED",
                            "UART connection restored"
                        )


        # ----------------------------------------------------
        # 5. ABNORMAL READING CONFIRMATION
        # ----------------------------------------------------

        abnormal_reading = (
            anomaly or data_inconsistent
        )

        if abnormal_reading:

            abnormal_streak += 1

        else:

            abnormal_streak = 0


        confirmed_abnormal = (
            abnormal_streak
            >= ABNORMAL_CONFIRMATION_CYCLES
        )


        # ----------------------------------------------------
        # 6. CONFIRMED COMMUNICATION DISCONNECTION
        # ----------------------------------------------------

        confirmed_communication_failure = (

            communication_isolated

            or uart_interruption

            or backend_isolation

            or backend_interruption

            or backend_status in [
                "ISOLATED",
                "TEMPORARY_INTERRUPTION"
            ]

            or uart_status == "NO_VALID_DATA"

        )


        # ----------------------------------------------------
        # 7. ISOLATION TRIGGER
        # ----------------------------------------------------

        isolation_trigger = (

            confirmed_communication_failure

            or confirmed_abnormal

        )


        # ----------------------------------------------------
        # 8. DETERMINE ISOLATION REASON
        # ----------------------------------------------------

        trigger_reason = None

        if confirmed_communication_failure:

            if uart_interruption or uart_status == "NO_VALID_DATA":

                trigger_reason = "UART_INTERRUPTION"

            elif backend_isolation or backend_status == "ISOLATED":

                trigger_reason = "BACKEND_ISOLATION"

            elif backend_interruption or backend_status == "TEMPORARY_INTERRUPTION":

                trigger_reason = "BACKEND_COMMUNICATION_INTERRUPTION"

            elif communication_isolated:

                trigger_reason = "COMMUNICATION_DISCONNECTION"

        elif confirmed_abnormal:

            trigger_reason = "THREE_CONSECUTIVE_ABNORMAL_CYCLES"


        # ----------------------------------------------------
        # 9. ACTIVATE SOFTWARE ISOLATION
        # ----------------------------------------------------

        if not software_isolated and isolation_trigger:

            software_isolated = True

            isolation_start_cycle = cycle

            isolation_reason = trigger_reason

            recovery_streak = 0

            add_event(
                event_history,
                sensor,
                cycle,
                "SOFTWARE_ISOLATION_STARTED",
                trigger_reason,
                "Sensor excluded from trusted surveillance decisions"
            )


        # ----------------------------------------------------
        # 10. CHECK RECOVERY CONDITIONS
        # ----------------------------------------------------

        backend_connected = (
            backend_status == "CONNECTED"
        )

        uart_connected = (
            uart_status == "CONNECTED"
        )

        communication_healthy = (
            communication_status == "HEALTHY"
            and not communication_degraded
        )

        data_reliable = (
            not anomaly
            and not data_inconsistent
            and not data_unknown
        )

        connectivity_reliable = (
            backend_connected
            and uart_connected
            and communication_healthy
            and not communication_isolated
            and not uart_interruption
            and not backend_isolation
            and not backend_interruption
            and not backend_suspected
            and not connectivity_unknown
        )


        # Battery warning alone does not prevent recovery.
        reliable_cycle = (
            data_reliable
            and connectivity_reliable
        )


        # ----------------------------------------------------
        # 11. DYNAMIC RECOVERY
        # ----------------------------------------------------

        if software_isolated:

            if reliable_cycle and not isolation_trigger:

                recovery_streak += 1

            else:

                recovery_streak = 0


            # -----------------------------------------------
            # RESTORE AFTER THREE RELIABLE CYCLES
            # -----------------------------------------------

            if recovery_streak >= RECOVERY_REQUIRED_CYCLES:

                software_isolated = False

                recovery_cycle = cycle

                add_event(
                    event_history,
                    sensor,
                    cycle,
                    "SOFTWARE_ISOLATION_RECOVERED",
                    "Three consecutive reliable cycles achieved",
                    f"Isolation started at cycle {isolation_start_cycle}"
                )


                isolation_events.append({

                    "sensor_id": sensor,

                    "isolation_start_cycle": isolation_start_cycle,

                    "isolation_end_cycle": cycle - 1,

                    "recovery_confirmed_cycle": recovery_cycle,

                    "duration_cycles": (
                        recovery_cycle - isolation_start_cycle
                    ),

                    "isolation_reason": isolation_reason,

                    "recovery_reason": (
                        "THREE_CONSECUTIVE_RELIABLE_CYCLES"
                    ),

                    "isolation_status": "RECOVERED"

                })


                isolation_start_cycle = None

                isolation_reason = None

                recovery_streak = 0


        # ----------------------------------------------------
        # 12. TRUST STATUS
        # ----------------------------------------------------

        data_unavailable = (
            confirmed_communication_failure
            or backend_suspected
            or uart_status == "RECOVERING"
            or backend_status == "RECOVERING"
        )


        if data_unavailable:

            trust_status = "DATA_UNAVAILABLE"

        elif software_isolated:

            trust_status = "UNTRUSTED"

        elif communication_degraded:

            trust_status = "DEGRADED"

        elif (
            anomaly
            or data_unknown
            or connectivity_unknown
            or battery_fault
            or battery_unknown
            or backend_suspected
        ):

            trust_status = "MONITOR"

        else:

            trust_status = "HEALTHY"


        # ----------------------------------------------------
        # 13. SOFTWARE ISOLATION STATUS
        # ----------------------------------------------------

        isolation_status = (
            "ON" if software_isolated else "OFF"
        )


        trusted_data_available = (
            not software_isolated
            and not data_unavailable
        )


        # ----------------------------------------------------
        # 14. RECORD CYCLE STATUS
        # ----------------------------------------------------

        status_records.append({

            "sensor_id": sensor,

            "cycle": cycle,

            "communication_status": communication_status,

            "uart_connection_status": uart_status,

            "backend_connection_status": backend_status,

            "battery_status": battery_status,

            "anomaly_flag": int(anomaly),

            "data_inconsistency_flag": int(data_inconsistent),

            "abnormal_reading_flag": int(abnormal_reading),

            "abnormal_streak": abnormal_streak,

            "confirmed_abnormal_flag": int(
                confirmed_abnormal
            ),

            "communication_failure_flag": int(
                confirmed_communication_failure
            ),

            "data_unavailable_flag": int(
                data_unavailable
            ),

            "recovery_streak": recovery_streak,

            "software_isolation_status": isolation_status,

            "software_isolated_flag": int(
                software_isolated
            ),

            "trusted_data_available": int(
                trusted_data_available
            ),

            "sensor_trust_status": trust_status

        })


        # ----------------------------------------------------
        # 15. UPDATE PREVIOUS STATES
        # ----------------------------------------------------

        previous_backend = backend_status

        previous_uart = uart_status

        previous_isolation = software_isolated


    # ========================================================
    # HANDLE SENSOR STILL ISOLATED AT DATASET END
    # ========================================================

    if software_isolated:

        last_cycle = int(sensor_df["cycle"].max())

        isolation_events.append({

            "sensor_id": sensor,

            "isolation_start_cycle": isolation_start_cycle,

            "isolation_end_cycle": None,

            "recovery_confirmed_cycle": None,

            "duration_cycles": (
                last_cycle - isolation_start_cycle + 1
            ),

            "isolation_reason": isolation_reason,

            "recovery_reason": "NOT_RECOVERED_IN_DATASET",

            "isolation_status": "ACTIVE_AT_DATASET_END"

        })


# ============================================================
# CREATE DATAFRAMES
# ============================================================

status_df = pd.DataFrame(status_records)

events_df = pd.DataFrame(event_history)

isolation_df = pd.DataFrame(isolation_events)


# ============================================================
# SENSOR TRUST SUMMARY
# ============================================================

summary_records = []


for sensor in EXPECTED_SENSORS:

    sensor_data = status_df[
        status_df["sensor_id"] == sensor
    ]

    latest = sensor_data.iloc[-1]


    summary_records.append({

        "sensor_id": sensor,

        "records_analysed": len(sensor_data),

        "healthy_cycles": (
            sensor_data["sensor_trust_status"]
            == "HEALTHY"
        ).sum(),

        "monitor_cycles": (
            sensor_data["sensor_trust_status"]
            == "MONITOR"
        ).sum(),

        "degraded_cycles": (
            sensor_data["sensor_trust_status"]
            == "DEGRADED"
        ).sum(),

        "untrusted_cycles": (
            sensor_data["sensor_trust_status"]
            == "UNTRUSTED"
        ).sum(),

        "data_unavailable_cycles": (
            sensor_data["sensor_trust_status"]
            == "DATA_UNAVAILABLE"
        ).sum(),

        "software_isolated_cycles": (
            sensor_data["software_isolated_flag"]
        ).sum(),

        "abnormal_reading_cycles": (
            sensor_data["abnormal_reading_flag"]
        ).sum(),

        "confirmed_abnormal_cycles": (
            sensor_data["confirmed_abnormal_flag"]
        ).sum(),

        "latest_sensor_status": (
            latest["sensor_trust_status"]
        ),

        "latest_isolation_status": (
            latest["software_isolation_status"]
        )

    })


summary_df = pd.DataFrame(summary_records)


# ============================================================
# SAVE OUTPUT FILES
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

status_df.to_csv(
    STATUS_FILE,
    index=False
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

events_df.to_csv(
    EVENT_FILE,
    index=False
)

isolation_df.to_csv(
    ISOLATION_FILE,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n\nSENSOR TRUST STATUS")
print("=" * 70)

print(
    status_df.pivot_table(
        index="sensor_id",
        columns="sensor_trust_status",
        values="cycle",
        aggfunc="count",
        fill_value=0
    ).to_string()
)


print("\n\nSENSOR TRUST SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))


print("\n\nSOFTWARE ISOLATION EVENTS")
print("=" * 70)

if not isolation_df.empty:

    print(isolation_df.to_string(index=False))

else:

    print("No software isolation events detected.")


print("\n\nSENSOR EVENT HISTORY")
print("=" * 70)

if not events_df.empty:

    print(events_df.to_string(index=False))

else:

    print("No events detected.")


# ============================================================
# OUTPUT FILES
# ============================================================

print("\n\nOUTPUT FILES")
print("=" * 70)

print(os.path.abspath(STATUS_FILE))

print(os.path.abspath(SUMMARY_FILE))

print(os.path.abspath(EVENT_FILE))

print(os.path.abspath(ISOLATION_FILE))


# ============================================================
# FINAL INFORMATION
# ============================================================

print("\n\nQGUARD STAGE 9 RULES")
print("=" * 70)

print("1. Three consecutive abnormal cycles trigger isolation.")

print("2. Confirmed communication disconnection triggers immediate isolation.")

print("3. UART interruption triggers immediate isolation.")

print("4. Backend isolation triggers immediate isolation.")

print("5. Three consecutive reliable cycles restore the sensor.")

print("6. Any fault during recovery resets the recovery counter.")

print("7. Battery warning alone does not trigger isolation.")

print("8. Backend reconnection alone does not restore sensor trust.")

print("\nSTAGE 9 COMPLETED SUCCESSFULLY.")