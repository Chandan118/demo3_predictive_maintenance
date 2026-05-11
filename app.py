import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
import time
import os
from generate_data import generate_sensor_data

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #111827;
        font-weight: bold;
        text-align: center;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #6B7280;
        text-align: center;
        margin-bottom: 30px;
    }
    .status-healthy {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        border: 2px solid #31C48D;
        animation: pulse 2s infinite;
    }
    .status-warning {
        background-color: #FDF6B2;
        color: #723B13;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        border: 2px solid #FACA15;
    }
    .status-danger {
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        border: 2px solid #F98080;
        animation: flash 1s infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.8; }
        100% { opacity: 1; }
    }
    @keyframes flash {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">⚙️ Robot Sensor AI Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Real-time Predictive Maintenance powered by Machine Learning.</p>', unsafe_allow_html=True)

DATA_FILE = "data/sensor_log.csv"

@st.cache_resource
def train_model():
    if not os.path.exists(DATA_FILE):
        generate_sensor_data()
    df = pd.read_csv(DATA_FILE)
    X = df[['temperature_c', 'vibration_mm_s', 'rotor_speed_rpm']]
    y = df['failure_risk']
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    return clf, df

clf, df = train_model()

if clf is None:
    st.error("Model failed to train.")
    st.stop()

# Layout
col_chart, col_status = st.columns([2, 1])

with col_status:
    st.subheader("System Status")
    status_placeholder = st.empty()
    metrics_placeholder = st.empty()

with col_chart:
    st.subheader("Live Sensor Feed")
    chart_placeholder = st.empty()

# Simulation Loop
if 'start_idx' not in st.session_state:
    st.session_state.start_idx = 0

if st.button("Start Live Feed Simulation"):
    # Simulate streaming data
    for i in range(st.session_state.start_idx, len(df), 5):
        current_data = df.iloc[:i+1]
        latest = df.iloc[i]
        
        # Predict
        features = [[latest['temperature_c'], latest['vibration_mm_s'], latest['rotor_speed_rpm']]]
        pred = clf.predict(features)[0]
        prob = clf.predict_proba(features)[0][1]
        
        # Update Chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=current_data.index[-100:], y=current_data['temperature_c'][-100:], name="Temp (°C)", line=dict(color="#E74694")))
        fig.add_trace(go.Scatter(x=current_data.index[-100:], y=current_data['vibration_mm_s'][-100:]*10, name="Vib (x10 mm/s)", line=dict(color="#3F83F8")))
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=400, template="plotly_white")
        chart_placeholder.plotly_chart(fig, use_container_width=True)
        
        # Update Metrics
        with metrics_placeholder.container():
            col1, col2 = st.columns(2)
            col1.metric("Temperature", f"{latest['temperature_c']:.1f} °C", delta=f"{latest['temperature_c'] - 70:.1f} °C")
            col2.metric("Vibration", f"{latest['vibration_mm_s']:.2f} mm/s")
        
        # Update Status
        if pred == 1:
            status_placeholder.markdown('<div class="status-danger">CRITICAL: FAILURE PREDICTED<br>Maintenance Required Immediately</div>', unsafe_allow_html=True)
        elif prob > 0.3:
            status_placeholder.markdown('<div class="status-warning">WARNING: ANOMALY DETECTED<br>Check Sensors</div>', unsafe_allow_html=True)
        else:
            status_placeholder.markdown('<div class="status-healthy">STATUS: HEALTHY<br>Operating Normally</div>', unsafe_allow_html=True)
        
        time.sleep(0.5) # Simulate delay
        st.session_state.start_idx = i

st.markdown("---")
st.markdown("**Tech Stack:** Python, Scikit-Learn (Random Forest), Pandas, Plotly, Streamlit")
