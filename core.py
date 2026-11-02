"""
core.py - the "engine room": loading data/model, making predictions,
explaining them, and the what-if / recommendation maths.
Every view (page) of the dashboard imports from here.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from features import FEATURES, LABELS, MODES, add_row_features

ROOT = Path(__file__).parent
MODELS = ROOT / "models"

# name shown to humans, unit, decimals
HUMAN = {
    "Temperature_C": ("Temperature", "°C", 1),
    "Vibration_Hz": ("Vibration", " Hz", 2),
    "Power_Consumption_kW": ("Power use", " kW", 2),
    "Network_Latency_ms": ("Network latency", " ms", 1),
    "Packet_Loss_%": ("Packet loss", "%", 2),
    "Quality_Control_Defect_Rate_%": ("Defect rate", "%", 2),
    "Production_Speed_units_per_hr": ("Production speed", " units/hr", 0),
    "Predictive_Maintenance_Score": ("Maintenance score", "", 2),
    "Error_Rate_%": ("Error rate", "%", 2),
    "Error_to_Output": ("Errors per output", "", 2),
    "Energy_Efficiency": ("Energy efficiency", " units/kW", 1),
    "Network_Reliability": ("Network reliability", "/100", 0),
    "Temp_Stability": ("Temperature stability", "", 2),
    "Vib_Stability": ("Vibration stability", "", 3),
    "Mode_Active": ("Mode: Active", "", 0),
    "Mode_Idle": ("Mode: Idle", "", 0),
    "Mode_Maintenance": ("Mode: Maintenance", "", 0),
}
SLIDERS = ["Error_Rate_%", "Production_Speed_units_per_hr", "Quality_Control_Defect_Rate_%",
           "Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Network_Latency_ms",
           "Packet_Loss_%", "Predictive_Maintenance_Score"]
E, S = "Error_Rate_%", "Production_Speed_units_per_hr"


def fmt(col, v):
    name, unit, dec = HUMAN[col]
    return f"{v:.{dec}f}{unit}"


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading factory data...")
def load_df():
    d = add_row_features(pd.read_parquet(MODELS / "scored.parquet"))
    d = d.sort_values(["Machine_ID", "Datetime"])
    d["Prev_Label"] = d.groupby("Machine_ID")["Pred_Label"].shift()
    d["Changed"] = d["Prev_Label"].notna() & (d["Prev_Label"] != d["Pred_Label"])
    d["Net_Band"] = pd.cut(d["Network_Reliability"], [-1, 40, 60, 101],
                           labels=["Poor", "Fair", "Good"]).astype(str)
    d["Day"] = d["Datetime"].dt.normalize()
    return d.sort_values(["Datetime", "Machine_ID"]).reset_index(drop=True)


@st.cache_resource
def get_model():
    return joblib.load(MODELS / "model.joblib")


@st.cache_resource
def get_explainer():
    return shap.TreeExplainer(get_model())


@st.cache_data
def get_meta():
    return json.loads((MODELS / "metrics.json").read_text())


def default_cursor(meta):
    """Start the replay a few days into the period the model has never seen."""
    return (pd.Timestamp(meta["test_start"]) + pd.Timedelta(days=3)).to_pydatetime()


def focus_machine(pick):
    """The machine every page is looking at: sidebar choice, else the tile clicked on the floor."""
    return pick if pick else st.session_state.get("floor_sel", 1)


def snapshot(df, t, window=6000):
    """The most recent reading of each machine at or before time t."""
    i = int(df["Datetime"].searchsorted(pd.Timestamp(t), side="right"))
    part = df.iloc[max(0, i - window):i]
    return part.groupby("Machine_ID").tail(1).set_index("Machine_ID").reindex(range(1, 51))


# ------------------------------------------------------------------ predicting
def predict_proba(rows: pd.DataFrame) -> np.ndarray:
    """rows must already have all FEATURES (use add_row_features first)."""
    return get_model().predict_proba(rows[FEATURES])


def explain(row_df: pd.DataFrame, cls: int) -> pd.Series:
    """SHAP: how many probability points each feature added/removed for class `cls`."""
    sv = np.array(get_explainer().shap_values(row_df[FEATURES]))   # (1, features, classes)
    return pd.Series(sv[0, :, cls] * 100, index=FEATURES)


def rule_lines(row) -> list:
    """Plain-English reading of the two metrics that really decide efficiency."""
    e, s = float(row[E]), float(row[S])
    out = []
    out.append(("bad" if e > 5 else "ok" if e > 2 else "great",
                f"Error rate is {e:.1f}% — " + ("above the 5% limit, so efficiency cannot be better than Low." if e > 5
                else "inside the limit, but above 2% so it cannot be High." if e > 2
                else "excellent (2% or below).")))
    out.append(("bad" if s <= 200 else "ok" if s <= 400 else "great",
                f"Production speed is {s:.0f} units/hr — " + ("at or below 200, which means Low." if s <= 200
                else "healthy, but needs more than 400 to reach High." if s <= 400
                else "fast (above 400).")))
    return out


# ------------------------------------------------------------------ what-if
def _expand(base: pd.DataFrame, n: int) -> pd.DataFrame:
    return base.loc[base.index.repeat(n)].reset_index(drop=True)


def sweep(base: pd.DataFrame, col: str, values) -> np.ndarray:
    rows = _expand(base, len(values))
    rows[col] = values
    return predict_proba(add_row_features(rows))


def grid_landscape(base: pd.DataFrame, ne=46, ns=46):
    es = np.linspace(0, 15, ne)
    ss = np.linspace(50, 500, ns)
    ee, sg = np.meshgrid(es, ss)
    rows = _expand(base, ne * ns)
    rows[E] = ee.ravel()
    rows[S] = sg.ravel()
    p = predict_proba(add_row_features(rows))
    return es, ss, p.reshape(ns, ne, 3)


def recommend(base: pd.DataFrame):
    """
    Smallest change to Error rate and/or Production speed that reaches a better class.
    Returns {target: {'errors_only':..., 'speed_only':..., 'combined':...}}.
    Distances are scaled by each metric's range so 1 point of error is comparable to 30 units/hr.
    """
    e0, s0 = float(base[E].iloc[0]), float(base[S].iloc[0])
    cur = int(predict_proba(base).argmax())
    res = {}
    es, ss, P = grid_landscape(base, 61, 61)
    cls = P.argmax(2)
    conf = P.max(2)
    EE, SS = np.meshgrid(es, ss)
    dist = np.sqrt(((EE - e0) / 15) ** 2 + ((SS - s0) / 450) ** 2)
    for tgt, name in ((1, "Medium"), (2, "High")):
        if cur >= tgt:
            continue
        ok = (cls >= tgt) & (conf >= 0.9) if tgt == 1 else (cls == 2) & (conf >= 0.9)
        out = {}
        if ok.any():
            k = np.where(ok, dist, np.inf).argmin()
            i, j = np.unravel_index(k, dist.shape)
            out["combined"] = (float(es[j]), float(ss[i]))
        # single-lever options (sweep fine 1-D)
        ev = np.linspace(0, 15, 301)
        pe = sweep(base, E, ev)
        m = (pe.argmax(1) >= tgt) & (pe.max(1) >= 0.9)
        if m.any():
            out["errors_only"] = (float(ev[np.where(m, np.abs(ev - e0), np.inf).argmin()]), s0)
        sv = np.linspace(50, 500, 301)
        ps = sweep(base, S, sv)
        m = (ps.argmax(1) >= tgt) & (ps.max(1) >= 0.9)
        if m.any():
            out["speed_only"] = (e0, float(sv[np.where(m, np.abs(sv - s0), np.inf).argmin()]))
        res[name] = out
    return cur, res


def flip_distances(base: pd.DataFrame, ranges: dict):
    """For each metric: how far (as % of its range) until the predicted class changes."""
    cur = int(predict_proba(base).argmax())
    rows = []
    for col in SLIDERS:
        lo, hi = ranges[col]["min"], ranges[col]["max"]
        v0 = float(base[col].iloc[0])
        vals = np.linspace(lo, hi, 121)
        cls = sweep(base, col, vals).argmax(1)
        flips = np.where(cls != cur)[0]
        if len(flips):
            d = np.abs(vals[flips] - v0).min()
            rows.append((col, d / (hi - lo) * 100, True))
        else:
            rows.append((col, 100.0, False))
    return pd.DataFrame(rows, columns=["col", "pct", "flips"])
