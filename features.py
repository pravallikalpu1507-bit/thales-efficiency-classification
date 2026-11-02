"""
features.py - shared by training AND the dashboard, so both always compute
the exact same columns.

Plain-words idea: raw sensor readings go in, and we add a few "smart columns"
(ratios and scores) that describe machine health better than single numbers.
"""
import numpy as np
import pandas as pd

LABELS = ["Low", "Medium", "High"]           # 0, 1, 2
LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}
MODES = ["Active", "Idle", "Maintenance"]

RAW = [
    "Temperature_C", "Vibration_Hz", "Power_Consumption_kW",
    "Network_Latency_ms", "Packet_Loss_%", "Quality_Control_Defect_Rate_%",
    "Production_Speed_units_per_hr", "Predictive_Maintenance_Score", "Error_Rate_%",
]
ENGINEERED = [
    "Error_to_Output", "Energy_Efficiency", "Network_Reliability",
    "Temp_Stability", "Vib_Stability",
]
MODE_COLS = [f"Mode_{m}" for m in MODES]
FEATURES = RAW + MODE_COLS + ENGINEERED

# Feature groups used for the "network vs sensor vs production" fairness test
GROUPS = {
    "Network only": ["Network_Latency_ms", "Packet_Loss_%", "Network_Reliability"],
    "Sensors only": ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW",
                     "Predictive_Maintenance_Score", "Temp_Stability", "Vib_Stability"],
    "Production & errors only": ["Production_Speed_units_per_hr", "Error_Rate_%",
                                 "Quality_Control_Defect_Rate_%", "Error_to_Output",
                                 "Energy_Efficiency"],
}


def load_and_sort(path):
    """Read the CSV, build a real datetime and put rows in time order."""
    df = pd.read_csv(path)
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Timestamp"], dayfirst=True)
    df = df.sort_values(["Datetime", "Machine_ID"]).reset_index(drop=True)
    return df


def add_row_features(df):
    """Features that can be computed from ONE reading (needed for what-if sliders)."""
    out = df.copy()
    out["Error_to_Output"] = out["Error_Rate_%"] / out["Production_Speed_units_per_hr"] * 100
    out["Energy_Efficiency"] = out["Production_Speed_units_per_hr"] / out["Power_Consumption_kW"]
    # 100 = perfect network, 0 = worst. Latency range 1-50 ms, loss range 0-5 %
    out["Network_Reliability"] = 100 - (
        out["Network_Latency_ms"] / 50 * 50 + out["Packet_Loss_%"] / 5 * 50
    )
    if "Operation_Mode" in out.columns:
        for m in MODES:
            out[f"Mode_{m}"] = (out["Operation_Mode"] == m).astype(int)
    return out


def add_stability(df, window=5):
    """Rolling spread of temperature / vibration per machine (needs time order)."""
    out = df.sort_values(["Machine_ID", "Datetime"]).copy()
    g = out.groupby("Machine_ID")
    out["Temp_Stability"] = g["Temperature_C"].transform(
        lambda s: s.rolling(window, min_periods=2).std()).fillna(0)
    out["Vib_Stability"] = g["Vibration_Hz"].transform(
        lambda s: s.rolling(window, min_periods=2).std()).fillna(0)
    return out.sort_values(["Datetime", "Machine_ID"]).reset_index(drop=True)


def build(path):
    df = load_and_sort(path)
    df = add_row_features(df)
    df = add_stability(df)
    df["y"] = df["Efficiency_Status"].map(LABEL_TO_ID)
    return df
