import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
import time
import os
from generate_data import generate_sensor_data

st.set_page_config(
    page_title="FleetGuard AI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #020917 0%, #070d1a 50%, #040b14 100%);
}

#MainMenu, footer, header { visibility: hidden; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070d1a 0%, #090f1f 100%);
    border-right: 1px solid rgba(251,191,36,0.12);
}

.hero-container {
    background: linear-gradient(135deg, rgba(251,191,36,0.07) 0%, rgba(245,158,11,0.07) 50%, rgba(239,68,68,0.06) 100%);
    border: 1px solid rgba(251,191,36,0.18);
    border-radius: 20px;
    padding: 40px;
    text-align: center;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}

.hero-title {
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #fbbf24, #f59e0b, #ef4444);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -1px;
}

.hero-subtitle {
    font-size: 1.05rem;
    color: rgba(226,232,240,0.5);
    margin-top: 10px;
    font-weight: 400;
}

.badge {
    display: inline-block;
    background: rgba(251,191,36,0.12);
    border: 1px solid rgba(251,191,36,0.3);
    color: #fbbf24;
    padding: 4px 16px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    margin-bottom: 16px;
}

.status-healthy {
    background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(5,150,105,0.12));
    border: 2px solid rgba(16,185,129,0.4);
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    font-size: 2.2rem;
    font-weight: 800;
    color: #10b981;
    animation: pulse-green 2s ease-in-out infinite;
    letter-spacing: 0.5px;
}

.status-danger {
    background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(185,28,28,0.12));
    border: 2px solid rgba(239,68,68,0.5);
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    font-size: 1.8rem;
    font-weight: 800;
    color: #ef4444;
    animation: flash-red 0.8s ease-in-out infinite;
    letter-spacing: 0.3px;
}

@keyframes pulse-green {
    0%, 100% { box-shadow: 0 0 15px rgba(16,185,129,0.2); }
    50% { box-shadow: 0 0 35px rgba(16,185,129,0.4); }
}

@keyframes flash-red {
    0%, 100% { box-shadow: 0 0 20px rgba(239,68,68,0.3); opacity: 1; }
    50% { box-shadow: 0 0 50px rgba(239,68,68,0.6); opacity: 0.85; }
}

.metric-card {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 20px 16px;
    text-align: center;
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #fbbf24;
}

.metric-value-danger {
    font-size: 2rem;
    font-weight: 700;
    color: #ef4444;
    animation: flash-red 0.8s ease-in-out infinite;
}

.metric-value-safe {
    font-size: 2rem;
    font-weight: 700;
    color: #10b981;
}

.metric-label {
    font-size: 0.7rem;
    color: rgba(148,163,184,0.65);
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-top: 6px;
}

.stButton > button {
    background: linear-gradient(135deg, #f59e0b, #ef4444) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    padding: 14px !important;
    letter-spacing: 0.3px !important;
    transition: all 0.3s ease !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 35px rgba(245,158,11,0.35) !important;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(251,191,36,0.2), transparent);
    margin: 20px 0;
}

.sidebar-label {
    color: rgba(148,163,184,0.7);
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}

.tech-pill {
    display: inline-block;
    background: rgba(251,191,36,0.1);
    border: 1px solid rgba(251,191,36,0.25);
    color: #fde68a;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 500;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)

# --- Hero ---
st.markdown("""
<div class="hero-container">
    <div class="badge">⚙️ Predictive AI · Random Forest · Real-Time Telemetry</div>
    <p class="hero-title">FleetGuard AI</p>
    <p class="hero-subtitle">Robotic Fleet Health Monitor · Industrial IoT Sensor Intelligence · Zero-Downtime Operations</p>
</div>
""", unsafe_allow_html=True)

# --- Data & Model ---
DATA_FILE = "data/sensor_log.csv"

@st.cache_resource
def train_model():
    if not os.path.exists(DATA_FILE):
        generate_sensor_data()
    df = pd.read_csv(DATA_FILE)
    X = df[['temperature_c', 'vibration_mm_s', 'rotor_speed_rpm']]
    y = df['failure_risk']
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X, y)
    return clf, df

clf, df = train_model()

if clf is None:
    st.error("Model failed to train.")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.markdown('<p class="hero-title" style="font-size:1.4rem; margin-bottom:4px;">⚙️ Fleet Control</p>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">🤖 Fleet Units</p>', unsafe_allow_html=True)
    unit = st.selectbox("Active Unit", ["Unit Alpha — Bay 1", "Unit Beta — Bay 2", "Unit Gamma — Bay 3"])
    st.markdown('<p class="sidebar-label" style="margin-top:16px;">⚡ Simulation Speed</p>', unsafe_allow_html=True)
    speed = st.slider("Update interval (sec)", 0.1, 1.5, 0.4, 0.1)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">📊 Alert Thresholds</p>', unsafe_allow_html=True)
    danger_prob = st.slider("Danger threshold (%)", 50, 95, 85) / 100
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">🛠 Technology Stack</p>', unsafe_allow_html=True)
    st.markdown("""
    <span class="tech-pill">Random Forest</span>
    <span class="tech-pill">Scikit-Learn</span>
    <span class="tech-pill">Pandas</span>
    <span class="tech-pill">Plotly</span>
    <span class="tech-pill">IoT Telemetry</span>
    """, unsafe_allow_html=True)

# --- Alert Banner ---
alert_placeholder = st.empty()
alert_placeholder.markdown('<div class="status-healthy">🟢 SYSTEM HEALTHY</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- KPI Row ---
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
prob_placeholder = kpi1.empty()
temp_placeholder = kpi2.empty()
vib_placeholder = kpi3.empty()
rpm_placeholder = kpi4.empty()
uptime_placeholder = kpi5.empty()

# Initialize
prob_placeholder.markdown('<div class="metric-card"><div class="metric-value-safe">—</div><div class="metric-label">Failure Probability</div></div>', unsafe_allow_html=True)
temp_placeholder.markdown('<div class="metric-card"><div class="metric-value">—</div><div class="metric-label">Motor Temperature</div></div>', unsafe_allow_html=True)
vib_placeholder.markdown('<div class="metric-card"><div class="metric-value">—</div><div class="metric-label">Vibration Level</div></div>', unsafe_allow_html=True)
rpm_placeholder.markdown('<div class="metric-card"><div class="metric-value">—</div><div class="metric-label">Rotor Speed</div></div>', unsafe_allow_html=True)
uptime_placeholder.markdown('<div class="metric-card"><div class="metric-value-safe">100%</div><div class="metric-label">System Uptime</div></div>', unsafe_allow_html=True)

st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)

# --- Charts ---
chart1_col, chart2_col = st.columns(2)
with chart1_col:
    chart1_placeholder = st.empty()
with chart2_col:
    chart2_placeholder = st.empty()

st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)

# Simulation
if 'start_idx' not in st.session_state:
    st.session_state.start_idx = 0

if st.button("🚀 Start Live Simulation", use_container_width=True):
    for i in range(st.session_state.start_idx, len(df), 5):
        current_data = df.iloc[:i+1]
        latest = df.iloc[i]

        features = [[latest['temperature_c'], latest['vibration_mm_s'], latest['rotor_speed_rpm']]]
        pred = clf.predict(features)[0]
        prob = clf.predict_proba(features)[0][1]
        prob_percent = int(prob * 100)

        # Alert banner
        if pred == 1 or prob > danger_prob:
            alert_placeholder.markdown('<div class="status-danger">🔴 WARNING: MOTOR FAILURE PREDICTED IN 4 HOURS — Maintenance Required Immediately</div>', unsafe_allow_html=True)
            prob_color = "metric-value-danger"
        else:
            alert_placeholder.markdown('<div class="status-healthy">🟢 SYSTEM HEALTHY</div>', unsafe_allow_html=True)
            prob_color = "metric-value-safe"

        # KPIs
        prob_placeholder.markdown(f'<div class="metric-card"><div class="{prob_color}">{prob_percent}%</div><div class="metric-label">Failure Probability</div></div>', unsafe_allow_html=True)
        temp_placeholder.markdown(f'<div class="metric-card"><div class="metric-value">{latest["temperature_c"]:.1f}°C</div><div class="metric-label">Motor Temperature</div></div>', unsafe_allow_html=True)
        vib_placeholder.markdown(f'<div class="metric-card"><div class="metric-value">{latest["vibration_mm_s"]:.2f}</div><div class="metric-label">Vibration (mm/s)</div></div>', unsafe_allow_html=True)
        rpm_placeholder.markdown(f'<div class="metric-card"><div class="metric-value">{latest["rotor_speed_rpm"]:.0f}</div><div class="metric-label">Rotor Speed (RPM)</div></div>', unsafe_allow_html=True)
        uptime_color = "metric-value-danger" if pred == 1 else "metric-value-safe"
        uptime_placeholder.markdown(f'<div class="metric-card"><div class="{uptime_color}">{"91.2%" if pred == 1 else "100%"}</div><div class="metric-label">System Uptime</div></div>', unsafe_allow_html=True)

        # Temperature chart
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=list(range(len(current_data['temperature_c'][-120:]))),
            y=current_data['temperature_c'][-120:].values,
            name="Motor Temp",
            line=dict(color="#f59e0b", width=2.5),
            fill='tozeroy',
            fillcolor='rgba(245,158,11,0.07)'
        ))
        fig1.add_hline(y=80, line_dash="dash", line_color="rgba(239,68,68,0.6)", annotation_text="⚠ Critical Threshold")
        fig1.update_layout(
            title="Motor Temperature (°C)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='rgba(226,232,240,0.7)', family='Inter'),
            margin=dict(l=10, r=10, t=40, b=10),
            height=300,
            showlegend=False,
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)')
        )
        chart1_placeholder.plotly_chart(fig1, use_container_width=True)

        # Vibration chart
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=list(range(len(current_data['vibration_mm_s'][-120:]))),
            y=current_data['vibration_mm_s'][-120:].values,
            name="Vibration",
            line=dict(color="#ef4444", width=2.5),
            fill='tozeroy',
            fillcolor='rgba(239,68,68,0.07)'
        ))
        fig2.add_hline(y=7, line_dash="dash", line_color="rgba(239,68,68,0.6)", annotation_text="⚠ Critical Threshold")
        fig2.update_layout(
            title="Vibration Level (mm/s)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='rgba(226,232,240,0.7)', family='Inter'),
            margin=dict(l=10, r=10, t=40, b=10),
            height=300,
            showlegend=False,
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)')
        )
        chart2_placeholder.plotly_chart(fig2, use_container_width=True)

        time.sleep(speed)
        st.session_state.start_idx = i
