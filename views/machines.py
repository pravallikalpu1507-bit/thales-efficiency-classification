"""views/machines.py - trends and history per machine."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
import theme
from theme import COL

SCORE = {"Low": 0.0, "Medium": 0.5, "High": 1.0}
SERIES = ["#E4DFCB", "#7FB2E5", "#D79BE0", "#9AD0C2", "#E8A87C"]
PROFILE = ["Error_Rate_%", "Production_Speed_units_per_hr", "Quality_Control_Defect_Rate_%",
           "Power_Consumption_kW", "Temperature_C", "Network_Latency_ms"]


def render(ctx):
    d = ctx.dfw
    if d.empty:
        st.warning("No readings match the current filters. Widen the time window or filters.")
        return
    mid = core.focus_machine(ctx.pick)
    chosen = st.multiselect("Machines to compare", list(range(1, 51)), default=[mid], key="m_sel",
                            format_func=lambda i: f"Machine {i:02d}", max_selections=5) or [mid]

    d = d.assign(score=d.Pred_Label.map(SCORE))
    daily = d.groupby(["Machine_ID", "Day"]).score.mean().unstack()

    # ---- fleet heatmap
    with theme.panel("Fleet heatmap · daily efficiency index per machine"):
        zmax = float(np.nanquantile(daily.values, 0.985))
        fig = go.Figure(go.Heatmap(
            z=daily.values, x=daily.columns, y=daily.index, zmin=0, zmax=max(zmax, 0.3),
            colorscale=[[0, "#2A1712"], [0.45, COL["Low"]], [0.75, COL["Medium"]], [1, COL["High"]]],
            colorbar=dict(thickness=10, len=0.9),
            hovertemplate="Machine %{y}<br>%{x|%d %b}<br>index %{z:.2f}<extra></extra>"))
        for m in chosen:
            fig.add_shape(type="rect", xref="paper", x0=0, x1=1, yref="y", y0=m - 0.5, y1=m + 0.5,
                          line=dict(color=COL["bone"], width=1.4))
        theme.style(fig, h=420, legend=False)
        fig.update_yaxes(autorange="reversed", dtick=5, title=None)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    a, b = st.columns([1.35, 1])
    with a:
        with theme.panel("Efficiency trend"):
            fig = go.Figure()
            fleet = daily.mean()
            fig.add_trace(go.Scatter(x=fleet.index, y=fleet.values, name="Fleet", mode="lines",
                                     line=dict(color=COL["mute"], width=1.5, dash="dot")))
            for k, m in enumerate(chosen):
                s = daily.loc[m]
                fig.add_trace(go.Scatter(x=s.index, y=s.rolling(3, min_periods=1).mean(),
                                         name=f"Machine {m:02d}", mode="lines",
                                         line=dict(color=SERIES[k % 5], width=2.4)))
            theme.style(fig, h=320)
            fig.update_yaxes(title="index (3-day average)", rangemode="tozero")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with b:
        with theme.panel("Class mix"):
            names, mixes = [], []
            for m in chosen + [None]:
                sub = d if m is None else d[d.Machine_ID == m]
                mixes.append(sub.Pred_Label.value_counts(normalize=True).reindex(core.LABELS).fillna(0) * 100)
                names.append("Fleet" if m is None else f"Machine {m:02d}")
            fig = go.Figure()
            for lab in ("Low", "Medium", "High"):
                fig.add_trace(go.Bar(y=names, x=[mx[lab] for mx in mixes], name=lab, orientation="h",
                                     marker_color=COL[lab],
                                     text=[f"{mx[lab]:.0f}%" if mx[lab] > 5 else "" for mx in mixes],
                                     textfont=dict(color="#0F100E")))
            theme.style(fig, h=320)
            fig.update_layout(barmode="stack")
            fig.update_xaxes(range=[0, 100], title="% of readings")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    c, e = st.columns(2)
    with c:
        with theme.panel("Historical pattern · what comes after each state?"):
            sub = d[d.Machine_ID.isin(chosen) & d.Prev_Label.notna()]
            tm = pd.crosstab(sub.Prev_Label, sub.Pred_Label, normalize="index").reindex(
                index=core.LABELS, columns=core.LABELS).fillna(0) * 100
            fig = go.Figure(go.Heatmap(
                z=tm.values, x=[f"→ {l}" for l in core.LABELS], y=[f"{l} →" for l in core.LABELS],
                text=[[f"{v:.0f}%" for v in r] for r in tm.values], texttemplate="%{text}",
                colorscale=[[0, COL["panel2"]], [1, COL["bone"]]], showscale=False, zmin=0, zmax=100))
            theme.style(fig, h=260, legend=False)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            low_stay = tm.loc["Low", "Low"]
            st.caption(f"After a Low reading, the next reading of the same machine is Low {low_stay:.0f}% of "
                       "the time — states are not 'sticky', so one bad reading is not a trend.")
    with e:
        with theme.panel("Machine profile · difference from fleet average"):
            mine = d[d.Machine_ID.isin(chosen)][PROFILE].mean()
            fleet_m = d[PROFILE].mean()
            diff = ((mine / fleet_m - 1) * 100)
            fig = go.Figure(go.Bar(
                y=[core.HUMAN[c][0] for c in PROFILE], x=diff.values, orientation="h",
                marker_color=[COL["High"] if (v < 0) == (c in ("Error_Rate_%", "Quality_Control_Defect_Rate_%",
                                                              "Power_Consumption_kW", "Network_Latency_ms",
                                                              "Temperature_C")) else COL["Low"]
                              for c, v in zip(PROFILE, diff.values)],
                text=[f"{v:+.1f}%" for v in diff.values], textposition="outside", cliponaxis=False))
            theme.style(fig, h=260, legend=False)
            lo, hi = min(0, diff.min()), max(0, diff.max())
            fig.update_xaxes(title="% vs fleet", zeroline=True,
                             range=[lo * 1.5 - 0.6, hi * 1.5 + 0.6])
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("Green = better than the fleet, red = worse. Differences this small mean the machines "
                       "behave almost identically.")
