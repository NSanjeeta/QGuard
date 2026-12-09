from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

import db
import backend
import sensor_placement_sim as placement
from config import SENSORS, TARGET_SENSOR, PARAMS, REQUIRED_CONSECUTIVE, C

st.set_page_config(page_title="QGUARD | Operations Console", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
db.init()
backend.initialize_dashboard_demo()

# ------------------------------- visual system
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Inter, sans-serif;}
.stApp {background: radial-gradient(circle at 12% 0%, #10213b 0, #080e1b 38%, #060a13 100%); color:#e8efff;}
section[data-testid="stSidebar"] {background:#070d18; border-right:1px solid #1b2c47;}
.block-container {padding-top:1.25rem; max-width:1600px;}
.qg-brand {font-size:1.5rem; letter-spacing:.22em; font-weight:800; color:#50d9f2; margin-bottom:0;}
.qg-sub {font-size:.68rem; letter-spacing:.18em; color:#8296b8; margin-top:0;}
.qg-header {background:linear-gradient(120deg,#101e33,#0b1424);border:1px solid #203653;border-radius:18px;padding:18px 24px;margin-bottom:18px;}
.qg-card {background:linear-gradient(145deg,#111d30,#0c1524);border:1px solid #203653;border-radius:15px;padding:17px 18px;min-height:112px;}
.qg-label {font-size:.72rem;letter-spacing:.14em;color:#91a6c7;font-weight:800;text-transform:uppercase;}
.qg-value {font-size:1.9rem;font-weight:800;margin-top:7px;color:#eaf1ff;}
.qg-muted {color:#8da0bf;font-size:.88rem;}
.qg-section {font-size:1.28rem;font-weight:750;margin:18px 0 10px 0;color:#edf3ff;}
.qg-alert {background:#171c2c;border:1px solid #384b69;border-radius:14px;padding:16px;min-height:145px;}
.qg-alert-red {border-color:#a94359;background:linear-gradient(140deg,#271b2b,#121827);}
.qg-alert-green {border-color:#176d54;}
.qg-pill {display:inline-block;border:1px solid #60718e;border-radius:99px;padding:5px 12px;font-size:.68rem;letter-spacing:.1em;font-weight:800;color:#d2ddf1;margin:8px 0;}
.qg-red {color:#ff6b7b}.qg-green {color:#35d99a}.qg-amber {color:#ffca55}.qg-cyan {color:#55d8f1}
div.stButton>button {border-radius:10px;border:1px solid #315477;background:#132640;color:#eaf3ff;font-weight:650;min-height:2.6rem;}
div.stButton>button:hover {border-color:#51d9f1;color:white;background:#193653;}
[data-testid="stDataFrame"] {border:1px solid #203653;border-radius:12px;overflow:hidden;}
hr {border-color:#20314c;}
</style>
""", unsafe_allow_html=True)

PAGES = ["Command Centre", "Sensor Telemetry", "Abnormality Monitoring", "Isolation & Coverage", "Recovery & Reintegration", "Event History"]
if "next_page" in st.session_state:
    st.session_state["nav_page"] = st.session_state.pop("next_page")
with st.sidebar:
    st.markdown('<div class="qg-brand">QGUARD</div><div class="qg-sub">SENSOR MONITORING & ASSURANCE</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("NAVIGATION", PAGES, key="nav_page", label_visibility="collapsed")
    st.markdown("---")
    st.caption("OPERATING MODE")
    current_mode = backend.get_operating_mode()
    mode_choice = st.radio(
        "Select data source", ["SIMULATION", "REAL_TIME"],
        index=0 if current_mode == "SIMULATION" else 1,
        format_func=lambda x: "Simulation · project dataset" if x == "SIMULATION" else "Real-time · hardware acquisition",
        key="qguard_mode_choice", label_visibility="collapsed",
    )
    if mode_choice != current_mode:
        backend.set_operating_mode(mode_choice)
        st.rerun()
    if current_mode == "SIMULATION":
        st.markdown('<span class="qg-pill" style="border-color:#a8791d;color:#ffca55">SIMULATION · RECORDED DATA</span>', unsafe_allow_html=True)
    else:
        rt_status = backend.realtime_adapter_status()
        if rt_status["connected"]:
            st.markdown('<span class="qg-pill" style="border-color:#176d54;color:#35d99a">REAL-TIME · CONNECTED</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="qg-pill" style="border-color:#a94359;color:#ff6b7b">REAL-TIME · UNAVAILABLE</span>', unsafe_allow_html=True)
            st.caption(rt_status["message"])
    if st.button("↻ Refresh console", width="stretch"):
        st.rerun()
    with st.expander("⚙ System settings"):
        st.write("Simulation source: `QGuard_dataset.csv`")
        st.write("Placement source: `sensor_placement_sim.py`")
        st.write("Coverage optimizer: `qguard_qaoa_optimizer.py`")
        st.write("Decision source: `backend.py` + SQLite")
        if current_mode == "REAL_TIME":
            st.write("Acquisition: " + backend.realtime_adapter_status()["message"])

mode = backend.get_operating_mode()
state = backend.demo_state() if mode == "SIMULATION" else {}
arch = db.architecture()
arch_map = {r.sensor_id: r.status for r in arch.itertuples()} if not arch.empty else {}
latest = backend.latest_sensor_readings()
battery = backend.battery_alert_state(25.0)
layout = st.cache_resource(placement.dashboard_layout)
best = layout()
positions = best["positions"]

# latest telemetry indexed by sensor
telemetry = {r.sensor_id: r._asdict() for r in latest.itertuples(index=False)} if not latest.empty else {}
active_sensors = [s for s in SENSORS if arch_map.get(s, "ACTIVE") == "ACTIVE"]
isolated_sensors = [s for s in SENSORS if arch_map.get(s, "ACTIVE") == "ISOLATED"]


def page_header(title, subtitle):
    mode = backend.get_operating_mode()
    badge = "SIMULATION" if mode == "SIMULATION" else "REAL-TIME"
    badge_color = "#a8791d" if mode == "SIMULATION" else "#176d54"
    st.markdown(f'<div class="qg-header"><div style="display:flex;justify-content:space-between;align-items:center;gap:20px"><div><div class="qg-brand">QGUARD</div><div class="qg-sub">OPERATIONS CONSOLE</div></div><div style="text-align:right"><div style="font-size:1.5rem;font-weight:750">{title}</div><div class="qg-muted">{subtitle}</div></div><span class="qg-pill" style="border-color:{badge_color};color:#ffca55">{badge}</span></div></div>', unsafe_allow_html=True)


def metric(label, value, note="", color="#eaf1ff"):
    st.markdown(f'<div class="qg-card"><div class="qg-label">{label}</div><div class="qg-value" style="color:{color}">{value}</div><div class="qg-muted">{note}</div></div>', unsafe_allow_html=True)


def architecture_figure(highlight=None, isolated=None, coverage=None):
    fig = go.Figure()
    # Background grid represents the 21 m x 21 m project area.
    fig.add_shape(type="rect", x0=0, y0=0, x1=placement.AREA_WIDTH, y1=placement.AREA_HEIGHT,
                  line=dict(color="#49617f", width=2), fillcolor="rgba(9,20,36,0.35)")
    # Normal footprints from the existing placement module.
    for sid in SENSORS:
        x, y = positions[sid]
        is_iso = sid in (isolated or [])
        color = "#ff596d" if is_iso else ("#3fd9a0" if arch_map.get(sid, "ACTIVE") == "ACTIVE" else "#ff596d")
        dash = "dash" if is_iso else "solid"
        fig.add_shape(type="circle", x0=x-placement.NORMAL_RADIUS_M, y0=y-placement.NORMAL_RADIUS_M,
                      x1=x+placement.NORMAL_RADIUS_M, y1=y+placement.NORMAL_RADIUS_M,
                      line=dict(color=color, width=2, dash=dash), fillcolor="rgba(45,190,170,0.06)" if not is_iso else "rgba(255,75,100,0.10)")
    if coverage is not None:
        # QAOA output is mapped onto the isolated sensor's original footprint.
        if len(coverage.get("gap_x", [])):
            fig.add_trace(go.Scatter(x=coverage["gap_x"], y=coverage["gap_y"], mode="markers",
                                     marker=dict(size=4, color="#ff5269", opacity=.85),
                                     name="Coverage gap", hovertemplate="Uncovered cell<extra></extra>"))
        for sid in coverage.get("selected", []):
            x, y = positions[sid]
            r = float(coverage.get("expanded_radius_m", 6.0))
            fig.add_shape(type="circle", x0=x-r, y0=y-r, x1=x+r, y1=y+r,
                          line=dict(color="#fbbf24", width=2, dash="dash"),
                          fillcolor="rgba(251,191,36,0.07)")
    for sid in SENSORS:
        x, y = positions[sid]
        is_iso = sid in (isolated or [])
        color = "#ff596d" if is_iso else "#36d99a"
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[sid], textposition="top center",
                                 marker=dict(size=18, color=color, line=dict(color="#eaf3ff", width=1.2)),
                                 name=f"{sid} · {arch_map.get(sid,'ACTIVE')}",
                                 hovertemplate=f"{sid}<br>Position: ({x:.2f}, {y:.2f}) m<br>Status: {arch_map.get(sid,'ACTIVE')}<extra></extra>"))
    fig.update_layout(height=490, margin=dict(l=10,r=10,t=20,b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a1423",
                      font=dict(color="#dce8fb"), xaxis=dict(title="X position (m)",range=[0,22],dtick=3,gridcolor="#233650",scaleanchor="y"),
                      yaxis=dict(title="Y position (m)",range=[0,22],dtick=3,gridcolor="#233650"),
                      legend=dict(orientation="h",y=-.18), showlegend=True)
    return fig


def param_frame(readings, evaluation):
    rows=[]
    for key,p in PARAMS.items():
        value=float(readings[key])
        ok=bool(evaluation["results"].get(key, False))
        rows.append({"Parameter":p["label"],"Current reading":value,"Unit":p["unit"],
                     "Reference range":f'{p["lower"]:g} to {p["upper"]:g}',
                     "Evaluation":"WITHIN LIMITS" if ok else "ABNORMAL"})
    return pd.DataFrame(rows)



def execute_qaoa_compensation(isolated_sensor, available_sensors, cycle_number):
    # All optimizer and coverage decisions are executed by backend.py.
    return backend.run_coverage_compensation(
        isolated_sensor=isolated_sensor,
        available_sensors=available_sensors,
        cycle=int(cycle_number),
    )

# --------------------------------- Command Centre
if page == "Command Centre":
    page_header("Command Centre", "Sensor health · placement architecture · operational alerts · live demonstration")
    abnormal = bool(state.get("abnormality_active"))
    battery_alerts = battery.get("alerts", []) if battery.get("available") else []
    cols=st.columns(5)
    vals=[("REGISTERED SENSORS",len(SENSORS),"Configured deployment", "#55d8f1"),
          ("ACTIVE SENSORS",len(active_sensors),"Logical architecture", "#35d99a"),
          ("ABNORMAL SENSOR",1 if abnormal else 0,"Backend demo state", "#ff6578" if abnormal else "#35d99a"),
          ("ISOLATED SENSORS",len(isolated_sensors),"Logical isolation", "#ff6578" if isolated_sensors else "#eaf1ff"),
          ("LOW BATTERY",len(battery_alerts),"Threshold ≤ 25%", "#ff6578" if battery_alerts else "#35d99a")]
    for c,(a,b,n,col) in zip(cols,vals):
        with c: metric(a,b,n,col)

    st.markdown('<div class="qg-section">Deployment architecture · 21 m × 21 m</div>',unsafe_allow_html=True)
    left,right=st.columns([1.55,1])
    with left:
        st.plotly_chart(architecture_figure(isolated=isolated_sensors),width="stretch",config={"displayModeBar":False})
        st.caption(f"Placement coordinates and {placement.NORMAL_RADIUS_M:.1f} m normal footprint are loaded from sensor_placement_sim.py. Ideal circular model; not measured RF coverage.")
    with right:
        st.markdown('<div class="qg-section">Live demo controls</div>',unsafe_allow_html=True)
        st.write("Run the demonstration from this dashboard. No VS Code interaction is required during the demo.")
        if backend.get_operating_mode() == "REAL_TIME":
            rt = backend.realtime_adapter_status()
            if rt["connected"]:
                st.success("Real-time acquisition is connected. Sensor state is sourced from the adapter.")
            else:
                st.error("REAL-TIME UNAVAILABLE · acquisition adapter is not connected. No dataset fallback is used.")
        elif not abnormal:
            if st.button("▶ Start live demo",width="stretch",type="primary"):
                try:
                    result=backend.trigger_demo_abnormality(TARGET_SENSOR)
                    st.session_state["last_trigger_result"]=result
                    st.rerun()
                except Exception as e: st.error(str(e))
        else:
            readings=state.get("abnormal_readings") or {}
            st.error(f"{state.get('abnormal_sensor')} abnormality active · dataset cycle {readings.get('cycle','—')}")
            st.info("Open the communication alert to inspect S3 and initiate isolation.")
        if backend.get_operating_mode() == "SIMULATION":
            if st.button("↩ Reset demo to original architecture",width="stretch"):
                backend.reset_demo_to_normal(); st.rerun()
        st.markdown('<div class="qg-section">Security alerts</div>',unsafe_allow_html=True)
        comm="S3 ABNORMAL · COMMUNICATION ALERT" if abnormal else "NO ACTIVE COMMUNICATION ALERT"
        comm_class="qg-alert qg-alert-red" if abnormal else "qg-alert qg-alert-green"
        st.markdown(f'<div class="{comm_class}"><b>COMMUNICATION MONITOR</b><br><span class="qg-pill">{comm}</span><div class="qg-muted">{"S3 communication parameters outside configured reference limits." if abnormal else "No triggered communication abnormality in the current demo state."}</div></div>',unsafe_allow_html=True)
        if abnormal and st.button("Inspect S3 alert →", key="inspect_s3_alert", width="stretch"):
            st.session_state["next_page"] = "Abnormality Monitoring"
            st.rerun()
        if battery_alerts:
            detail=" · ".join(f"{a['sensor_id']} {a['battery_percent']:.1f}%" for a in battery_alerts)
            st.markdown(f'<div class="qg-alert qg-alert-red" style="margin-top:10px"><b>BATTERY ALERT</b><br><span class="qg-pill">LOW BATTERY</span><div class="qg-muted">{detail} · threshold {battery["threshold"]:.0f}%</div></div>',unsafe_allow_html=True)
        else:
            st.markdown('<div class="qg-alert qg-alert-green" style="margin-top:10px"><b>BATTERY ALERT</b><br><span class="qg-pill">NO LOW-BATTERY ALERT</span><div class="qg-muted">All available recorded battery readings are above threshold.</div></div>',unsafe_allow_html=True)
        st.markdown('<div class="qg-alert" style="margin-top:10px"><b>THREATS MONITOR</b><br><span class="qg-pill">FEED NOT CONNECTED</span><div class="qg-muted">Threat detection module is not connected yet. This is separate from sensor abnormality.</div></div>',unsafe_allow_html=True)

    st.markdown('<div class="qg-section">Sensor status overview</div>',unsafe_allow_html=True)
    rows=[]
    for sid in SENSORS:
        r=telemetry.get(sid,{})
        rows.append({"Sensor":sid,"Type":r.get("sensor_type","—"),"Zone":r.get("zone_id","—"),
                     "Architecture":arch_map.get(sid,"ACTIVE"),"Battery":f"{float(r.get('battery_percent',np.nan)):.1f}%" if pd.notna(r.get('battery_percent',np.nan)) else "—",
                     "RSSI":f"{float(r.get('rssi_dbm',np.nan)):.0f} dBm" if pd.notna(r.get('rssi_dbm',np.nan)) else "—"})
    st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)

# --------------------------------- Sensor Telemetry
elif page == "Sensor Telemetry":
    page_header("Sensor Telemetry","Dataset-backed sensor telemetry · simulation mode")
    if latest.empty:
        st.warning("QGuard_dataset.csv is not available beside app.py.")
    else:
        avg_b=float(latest.battery_percent.mean())
        avg_r=float(latest.rssi_dbm.mean())
        c=st.columns(4)
        for col,(label,val,note) in zip(c,[("TOTAL SENSORS",len(latest),"Latest recorded rows"),("ONLINE",len(latest),"Recorded dataset; not live hardware"),("AVERAGE BATTERY",f"{avg_b:.1f}%","Across latest sensor rows"),("AVERAGE RSSI",f"{avg_r:.1f} dBm","Across latest sensor rows")]):
            with col: metric(label,val,note)
        st.markdown('<div class="qg-section">Latest sensor measurements</div>',unsafe_allow_html=True)
        show=latest[[c for c in ["sensor_id","sensor_type","zone_id","reading_value","battery_percent","rssi_dbm","response_time_ms","packet_rate_ppm","missed_messages","cycle"] if c in latest.columns]].copy()
        st.dataframe(show,width="stretch",hide_index=True)
        c1,c2=st.columns(2)
        with c1:
            fig=go.Figure(go.Bar(x=latest.sensor_id,y=latest.battery_percent,marker_color=["#ff6478" if v<=25 else "#24c78a" for v in latest.battery_percent]))
            fig.update_layout(title="Battery level by sensor",yaxis_title="Battery (%)",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#0b1524",font_color="#dce8fb",height=330)
            st.plotly_chart(fig,width="stretch")
        with c2:
            fig=go.Figure(go.Bar(x=latest.sensor_id,y=latest.rssi_dbm,marker_color="#55cce8"))
            fig.update_layout(title="RSSI by sensor",yaxis_title="RSSI (dBm)",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#0b1524",font_color="#dce8fb",height=330)
            st.plotly_chart(fig,width="stretch")
        st.caption("These are the latest recorded rows in QGuard_dataset.csv. Refreshing the dashboard does not create new physical measurements.")

# --------------------------------- Abnormality Monitoring
elif page == "Abnormality Monitoring":
    page_header("Abnormality Monitoring","Four configured communication parameters · backend evaluation")
    if state.get("abnormality_active") and state.get("abnormal_readings"):
        sid=state.get("abnormal_sensor",TARGET_SENSOR); readings=state["abnormal_readings"]
        st.error(f"ABNORMALITY TRIGGERED · {sid} · source dataset cycle {readings.get('cycle')}")
        evaluation=backend.evaluate_observation({k:readings[k] for k in PARAMS})
        frame=param_frame(readings, evaluation)
        st.dataframe(frame,width="stretch",hide_index=True)
        if evaluation["reasons"]:
            st.markdown("**Backend evaluation findings**")
            for reason in evaluation["reasons"]: st.warning(reason)
        else: st.success("All four configured parameters are within reference limits.")
        if arch_map.get(sid) != "ISOLATED":
            if st.button(f"🔒 Isolate {sid}", type="primary", width="stretch"):
                try:
                    backend.isolate_demo_sensor(sid)
                    st.session_state["next_page"] = "Isolation & Coverage"
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        else:
            st.success(f"{sid} is logically isolated.")
        st.caption("RSSI, response time, packet rate and missed messages are the project's abnormality/recovery parameters. Battery is a separate operational alert.")
    else:
        st.info("No abnormality event is active. Start the live demo from Command Centre. The communication alert will appear here when the dataset event is active.")
    st.markdown('<div class="qg-section">Configured reference limits</div>',unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{"Parameter":p["label"],"Unit":p["unit"],"Baseline median":p["median"],"Lower limit":p["lower"],"Upper limit":p["upper"]} for p in PARAMS.values()]),width="stretch",hide_index=True)
    st.caption("Prototype limits from config.py; they are not validated deployment specifications.")

# --------------------------------- Isolation & Coverage
elif page == "Isolation & Coverage":
    page_header("Isolation & Coverage", "QAOA-selected alternate sensors · expanded simulated footprints · measured coverage gap")
    if TARGET_SENSOR not in isolated_sensors:
        st.info("Isolate the abnormal sensor from its alert details to calculate alternate coverage.")
        st.plotly_chart(architecture_figure(), width="stretch", config={"displayModeBar":False})
    else:
        candidates = [s for s in active_sensors if s != TARGET_SENSOR]
        if not candidates:
            st.error("No active candidate sensors are available for coverage compensation.")
        else:
            try:
                active_state = backend.demo_state()
                active_readings = active_state.get("abnormal_readings") or {}
                cycle_number = int(active_readings.get("cycle", 1))
                with st.spinner("Evaluating radius expansion and running QAOA sensor-combination optimization…"):
                    result = execute_qaoa_compensation(TARGET_SENSOR, candidates, cycle_number)
                qres = result["qaoa"]
                c = st.columns(4)
                cards = [
                    ("ISOLATED FOOTPRINT", f"{result['target_area_m2']:.2f} m²", "Original 3.5 m footprint", "#eaf1ff"),
                    ("COMPENSATED", f"{result['compensated_percent']:.1f}%", f"{result['compensated_area_m2']:.2f} m² covered", "#35d99a"),
                    ("COVERAGE GAP", f"{result['gap_percent']:.1f}%", f"{result['gap_area_m2']:.2f} m² uncovered", "#ff6578"),
                    ("QAOA SENSOR SET", len(result["selected"]), "+".join(result["selected"]) or "No selected sensors", "#55d8f1"),
                ]
                for col, item in zip(c, cards):
                    with col: metric(*item)
                st.markdown('<div class="qg-section">Coverage compensation architecture</div>', unsafe_allow_html=True)
                st.plotly_chart(architecture_figure(isolated=[TARGET_SENSOR], coverage=result), width="stretch",
                                config={"displayModeBar":False})
                st.markdown(f"**QAOA-selected combination:** {', '.join(result['selected']) if result['selected'] else 'NONE'}")
                a, b = st.columns(2)
                with a:
                    st.metric("Optimization radius", f"{result['expanded_radius_m']:.1f} m", "Simulated footprint assumption")
                    st.metric("QAOA sampled combination", qres.get("qaoa_sampled_combination", "—"))
                    st.metric("Raw sampled-set probability", f"{100*qres.get('qaoa_selected_combination_probability', 0):.2f}%")
                with b:
                    st.metric("Classical benchmark", qres.get("classical_best_combination", "—"))
                    st.metric("Coverage matches classical best", "YES" if qres.get("qaoa_matches_classical_best_coverage") else "NO")
                    st.metric("Geometry verification", qres.get("classical_geometry_verification", "—"))
                with st.expander("Radius expansion profile"):
                    st.dataframe(result["profile"], width="stretch", hide_index=True)
                st.caption("QAOA runs on the local Qiskit statevector simulator. The 6 m radius is a simulation assumption; it does not physically increase sensor range.")
            except ImportError as exc:
                st.error("QAOA dependencies are missing. Install the project requirements, including Qiskit, then restart Streamlit.")
                st.code(str(exc))
            except Exception as exc:
                st.error(f"Coverage optimization could not complete: {exc}")

# --------------------------------- Recovery & Reintegration
elif page == "Recovery & Reintegration":
    page_header("Recovery & Reintegration","Existing Stage 11 verification · five consecutive valid observations · Stage 12 checks")
    if backend.get_operating_mode() == "REAL_TIME":
        rt = backend.realtime_adapter_status()
        if not rt["connected"]:
            st.error("REAL-TIME acquisition is unavailable. Recovery verification is not run on simulated scenarios in this mode.")
        else:
            st.info("Live recovery observation ingestion must be connected to the acquisition adapter before this control can be enabled.")
    elif TARGET_SENSOR not in isolated_sensors:
        st.info("S3 must be logically isolated before recovery scenarios can be executed. Use the Command Centre alert controls.")
    else:
        st.markdown('<div class="qg-section">Demo scenario selection</div>',unsafe_allow_html=True)
        scenario=st.radio("Choose a backend scenario",["Successful Recovery","Failed Recovery","Intermittent Recovery"],horizontal=True)
        st.caption("Scenario selection generates simulated observations in backend.py. It does not manually set the recovery result.")
        if st.button("▶ Run recovery verification",type="primary"):
            try:
                result=backend.run_dashboard_recovery(scenario)
                st.session_state["last_recovery_result"]=result
                st.rerun()
            except Exception as e: st.error(str(e))
    runs=db.runs()
    if not runs.empty:
        run=runs.iloc[0]
        st.markdown('<div class="qg-section">Latest recovery run</div>',unsafe_allow_html=True)
        c=st.columns(4)
        for col,(label,val,note,colr) in zip(c,[("RUN ID",f"#{int(run.run_id)}",str(run.scenario),"#55d8f1"),("RESULT",run.status,"Backend verification", "#35d99a" if run.status=="RECOVERED" else "#ff6578"),("VALID STREAK",f"{int(run.consecutive)}/{REQUIRED_CONSECUTIVE}","Consecutive observations","#eaf1ff"),("OBSERVATIONS",f"{int(run.n_pass)}/{int(run.n_obs)}","Passed / total","#eaf1ff")]):
            with col: metric(label,val,note,colr)
        obs=db.run_obs(int(run.run_id))
        if not obs.empty:
            st.markdown("**Parameter-wise verification observations**")
            st.dataframe(obs[[c for c in ["obs_no","rssi","response_ms","packet_rate","missed","rssi_ok","response_ms_ok","packet_rate_ok","missed_ok","overall_ok","streak","fail_reasons"] if c in obs.columns]],width="stretch",hide_index=True)
        rein=db.reintegrations()
        if not rein.empty and int(rein.iloc[0].run_id)==int(run.run_id):
            r=rein.iloc[0]
            if r.decision=="REINTEGRATED":
                st.success("S3 logically reintegrated; original architecture restored.")
                st.markdown('<div class="qg-section">Restored deployment architecture</div>',unsafe_allow_html=True)
                st.plotly_chart(architecture_figure(),width="stretch",config={"displayModeBar":False})
                st.caption("The diagram reflects the updated logical architecture state from SQLite and the original placement coordinates. It does not imply physical reconnection.")
            else:
                st.error(f"Reintegration blocked: {r.failed_checks}")
                st.warning("S3 remains isolated; original coverage has not been restored.")
        elif run.status!="RECOVERED":
            st.warning("Recovery not authorized. S3 remains isolated; the original architecture is not restored.")
        else:
            st.warning("Recovery passed, but no reintegration record is available for this run.")
    else:
        st.caption("No recovery run has been recorded yet.")

# --------------------------------- Event History
elif page == "Event History":
    page_header("Event History","Append-only audit trail of dashboard actions and backend decisions")
    events=db.events()
    if events.empty: st.info("No events recorded yet.")
    else:
        c1,c2=st.columns(2)
        with c1: sensor_filter=st.selectbox("Sensor",["All"]+SENSORS)
        with c2: type_filter=st.selectbox("Event type",["All"]+sorted(events.event_type.dropna().unique().tolist()))
        view=events.copy()
        if sensor_filter!="All": view=view[view.sensor_id==sensor_filter]
        if type_filter!="All": view=view[view.event_type==type_filter]
        st.dataframe(view[[c for c in ["event_id","ts","sensor_id","event_type","status","source","detail"] if c in view.columns]],width="stretch",hide_index=True)
        st.download_button("Download event history CSV",view.to_csv(index=False).encode("utf-8"),"qguard_event_history.csv","text/csv")
    hist=db.arch_history()
    with st.expander("Architecture state history"):
        st.dataframe(hist,width="stretch",hide_index=True)
