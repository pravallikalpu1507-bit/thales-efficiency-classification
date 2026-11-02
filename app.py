"""
app.py - the dashboard. Run with:   streamlit run app.py
"""
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import streamlit as st

import core
import theme
from features import MODES
from views import findings, floor, machines, monitor, whatif, why

st.set_page_config(page_title="Floor Sense · Efficiency Watch", page_icon="▦", layout="wide",
                   initial_sidebar_state="expanded")
theme.inject()

df = core.load_df()
meta = core.get_meta()

# ------------------------------------------------------------------ masthead
cursor = st.session_state.get("cursor_val", core.default_cursor(meta))
st.markdown(
    f'<div class="mast"><div><div class="eyebrow">THALES GROUP · SMART FACTORY · 6G</div>'
    f'<h1>Floor <b>Sense</b></h1>'
    f'<div class="sub">AI-based manufacturing efficiency classification using sensor, production and 6G '
    f'network data — what is the efficiency state of every machine right now?</div></div>'
    f'<div class="stamp">{meta["machines"]} machines · {meta["rows"]:,} readings<br>'
    f'model <span>{meta["production_model"]}</span><br>'
    f'clock <span>{pd.Timestamp(cursor):%d %b %Y · %H:%M}</span></div></div>',
    unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar filters
d0, d1 = df.Datetime.min().date(), df.Datetime.max().date()
with st.sidebar:
    st.markdown("### Control panel")
    pick = st.selectbox("Machine focus", [0] + list(range(1, 51)),
                        format_func=lambda i: "Auto · click the floor" if i == 0 else f"Machine {i:02d}")
    modes = st.multiselect("Operation mode", MODES, default=MODES)
    bands = st.multiselect("Network quality", ["Good", "Fair", "Poor"], default=["Good", "Fair", "Poor"])
    st.caption("Good ≥ 60 · Fair 40–60 · Poor < 40 on the 0–100 network reliability score.")
    win = st.slider("Time window", d0, d1, (d0, d1), format="DD MMM")
    thr = st.slider("Borderline threshold", 0.50, 0.99, 0.90, 0.01,
                    help="Predictions below this confidence are flagged for a human check.")
    st.caption("The time window, mode and network filters apply to the Machines and Monitor pages and "
               "dim tiles on the Floor.")

mask = (df.Datetime.dt.date >= win[0]) & (df.Datetime.dt.date <= win[1]) \
    & df.Operation_Mode.isin(modes or MODES) & df.Net_Band.isin(bands or ["Good", "Fair", "Poor"])
ctx = SimpleNamespace(df=df, dfw=df[mask], meta=meta, modes=modes or MODES,
                      bands=bands or ["Good", "Fair", "Poor"], thr=thr, pick=pick or None)

# first visit: open on the least-certain machine so the demo is interesting
if "floor_sel" not in st.session_state:
    s = core.snapshot(df, core.default_cursor(meta))
    st.session_state.floor_sel = int(s.Confidence.idxmin())

# ------------------------------------------------------------------ navigation
VIEWS = {"Floor": floor, "Machines": machines, "Why": why, "What-if lab": whatif,
         "Monitor": monitor, "Findings": findings}
st.session_state.setdefault("view", "Floor")


def _keep_view():
    """Clicking the active tab again would blank the page, so restore the last one."""
    if st.session_state.view is None:
        st.session_state.view = st.session_state.get("_last_view", "Floor")


chosen = st.segmented_control("View", list(VIEWS), key="view", label_visibility="collapsed",
                              on_change=_keep_view) or st.session_state.get("_last_view", "Floor")
st.session_state._last_view = chosen
st.write("")
VIEWS[chosen].render(ctx)
