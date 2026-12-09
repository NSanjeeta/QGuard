QGUARD LIVE DEMO - ROOT PROJECT INTEGRATION

Put/replace these files directly in your existing QuantumGuard project ROOT:
  app.py
  backend.py
  sensor_placement_sim.py
  requirements.txt

Keep your existing root files unchanged:
  config.py
  db.py
  QGuard_dataset.csv
  qguard_qaoa_optimizer.py
  qguard_adaptive_coverage.py
  qguard_autoencoder.py
  data/ and models/

Do NOT create a separate dashboard folder. Do NOT duplicate backend, config,
db, dataset, placement, or QAOA files.

Install dependencies from the project root:
  python -m pip install -r requirements.txt

Run from the project root:
  streamlit run app.py

DEMO FLOW
1. Command Centre -> Start live demo.
2. The dataset-backed S3 communication alert appears under Security Alerts.
3. Open the alert -> Abnormality Monitoring.
4. Inspect the four configured parameters, then isolate S3.
5. Isolation & Coverage runs the existing qguard_qaoa_optimizer.py QAOA routine.
6. Recovery & Reintegration -> choose Successful / Failed / Intermittent and run.
7. A successful result goes through existing backend reintegration checks; a failed
   result leaves S3 isolated. Original placement is shown after reintegration.
8. Event History retains the action and decision history.

TECHNICAL SCOPE
- Sensor coordinates and original 3.5 m footprints are obtained from
  sensor_placement_sim.py.
- The QAOA optimizer is imported from qguard_qaoa_optimizer.py and called directly.
  Its 6.0 m expanded footprint is a simulation assumption, not a physical range
  increase. It uses Qiskit's local StatevectorSampler, not quantum hardware.
- Dataset readings are recorded/simulated values, not live hardware measurements.
- Battery is a separate operational alert (25% threshold in the demo).
- Threat monitor remains FEED NOT CONNECTED until Module 2 is integrated.
- The dashboard does not create or imply physical sensor reconnection.
- The SQLite database is append-only. Back up qguard.db before testing if you
  need to preserve a particular demo state; do not delete it to reset the UI.

IMPORTANT
The uploaded project files did not include a live hardware acquisition adapter.
This is a dashboard-operated dataset simulation. The QAOA module requires Qiskit;
install requirements before running coverage optimization.
