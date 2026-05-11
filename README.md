# ⚙️ Predictive Maintenance (Robot Sensor AI)

A live dashboard utilizing Machine Learning to monitor robotic sensor data in real-time, predicting hardware failures before they occur. This saves factories and medical labs millions in unplanned downtime.

**Developed by Chandan Sheikder, PhD Researcher.**

![UI Mockup](https://via.placeholder.com/800x400.png?text=Predictive+Maintenance+Dashboard)

## 📌 The Problem
Industrial robots and medical equipment run 24/7. When a component (like a motor or a turbofan) breaks unexpectedly, it halts the entire assembly line or surgery, costing massive amounts of money and risking lives. Traditional maintenance relies on fixed schedules, which is inefficient.

## 💡 The Solution
By applying Machine Learning (Random Forest / XGBoost) to real-time sensor streams (temperature, vibration, speed), we can predict anomalies and failures hours or days in advance. This allows for scheduled *predictive* maintenance.

## 🛠 Tech Stack
- **Language:** Python
- **Machine Learning:** Scikit-Learn
- **Data Handling:** Pandas & NumPy
- **Visualizations:** Plotly
- **Frontend UI:** Streamlit

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Sensor Data
This script creates a simulated dataset of normal operation followed by a degradation sequence leading to failure.
```bash
python generate_data.py
```

### 3. Run the Dashboard
```bash
streamlit run app.py
```
Click **"Start Live Feed Simulation"** to watch the AI analyze the streaming data in real-time. The dashboard will flash red when a failure is imminent.
