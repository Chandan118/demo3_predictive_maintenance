import pandas as pd
import numpy as np
import os

def generate_sensor_data(num_samples=1000):
    np.random.seed(42)
    
    # Time series
    time = pd.date_range(start="2024-01-01", periods=num_samples, freq="1Min")
    
    # Normal behavior
    temp = np.random.normal(loc=70.0, scale=2.0, size=num_samples)
    vibration = np.random.normal(loc=5.0, scale=0.5, size=num_samples)
    speed = np.random.normal(loc=1500.0, scale=10.0, size=num_samples)
    
    # Failure injection
    # Introduce a gradual degradation towards the end
    failure_start = int(num_samples * 0.8)
    degradation = np.linspace(0, 15, num_samples - failure_start)
    
    temp[failure_start:] += degradation
    vibration[failure_start:] += (degradation * 0.2)
    speed[failure_start:] -= (degradation * 5)
    
    # Labels: 0 for normal, 1 for failure risk (if temp > 80 or vibration > 7)
    labels = np.where((temp > 80) | (vibration > 7.0), 1, 0)
    
    df = pd.DataFrame({
        "timestamp": time,
        "temperature_c": temp,
        "vibration_mm_s": vibration,
        "rotor_speed_rpm": speed,
        "failure_risk": labels
    })
    
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/sensor_log.csv", index=False)
    print("Generated synthetic sensor data: data/sensor_log.csv")

if __name__ == "__main__":
    generate_sensor_data()
