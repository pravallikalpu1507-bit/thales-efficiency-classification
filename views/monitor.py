"""views/monitor.py - operational monitoring: modes, network vs sensors, model comparison."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
import theme
from theme import COL

IMPACT = ["Error_Rate_%", "Production_Speed_units_per_hr", "Quality_Control_Defect_Rate_%",
          "Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Predictive_Maintenance_Score",
          "Network_Latency_ms", "Packet_Loss_%"]
NETWORK = {"Network_Latency_ms", "Packet_Loss_%"}


def _mix_bars(d, col, order, title):
    mix = pd.crosstab(d[col], d.Pred_Label, normalize="index").reindex(order) * 100
    fig = go.Figure()
    for lab in ("Low", "Medium", "High"):
        fig.add_trace(go.Bar(y=mix.index, x=mix[lab], name=lab, orientation="h", marker_color=COL[lab],
                             text=[f"{v:.0f}%" if v > 6 else "" for v in mix[lab]],
                             textfont=dict(color="#0F100E")))
    theme.style(fig, h=230)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], title="% of readings")
    fig.update_yaxes(autorange="reversed")
    return fig


def render(ctx):
    d, meta = ctx.dfw, ctx.meta
    if d.empty:
        st.warning("No readings match the current filters.")
        return
    prod = meta["production_model"]

    a, b = st.columns(2)
    with a:
        with theme.panel("Efficiency by operation mode"):
            st.plotly_chart(_mix_bars(d, "Operation_Mode", core.MODES, ""), width="stretch",
                            config={"displayModeBar": False})
            st.caption("Idle and Maintenance machines are rated exactly like Active ones — the operation "
                       "mode does not change the efficiency label.")
    with b:
        with theme.panel("Efficiency by network quality"):
            st.plotly_chart(_mix_bars(d, "Net_Band", ["Good", "Fair", "Poor"], ""), width="stretch",
                            config={"displayModeBar": False})
            st.caption("Good, fair and poor 6G links all show the same mix of High / Medium / Low.")

    c, e = st.columns(2)
    with c:
        with theme.panel("Network vs sensor impact · does the metric change the outcome?"):
            rows = []
            for col in IMPACT:
                q = pd.qcut(d[col], 3, labels=False, duplicates="drop")
                share = d.groupby(q).Efficiency_Status.apply(lambda s: (s == "Low").mean() * 100)
                rows.append((col, share.max() - share.min()))
            imp = pd.DataFrame(rows, columns=["col", "spread"]).sort_values("spread")
            fig = go.Figure(go.Bar(
                y=[core.HUMAN[c][0] for c in imp.col], x=imp.spread, orientation="h",
                marker_color=[COL["Medium"] if c in NETWORK else COL["bone"] if s > 5 else COL["edge"]
                              for c, s in zip(imp.col, imp.spread)],
                text=[f"{v:.1f} pts" for v in imp.spread], textposition="outside", cliponaxis=False))
            theme.style(fig, h=340, legend=False)
            fig.update_xaxes(title="swing in % of Low readings (best third vs worst third)",
                             range=[0, max(imp.spread) * 1.22])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("Amber bars are the 6G network metrics. The longer the bar, the more that metric "
                       "moves the efficiency outcome.")
    with e:
        with theme.panel("Fair test · models trained on one group of inputs"):
            ab = meta["ablation"]
            order = ["Network only", "Sensors only", "Production & errors only", "Everything except network",
                     "Everything"]
            fig = go.Figure(go.Bar(
                y=order, x=[ab[k]["macro_f1"] for k in order], orientation="h",
                marker_color=[COL["Medium"], COL["edge"], COL["bone"], COL["bone"], COL["High"]],
                text=[f'{ab[k]["macro_f1"]:.2f}' for k in order], textposition="outside", cliponaxis=False))
            theme.style(fig, h=340, legend=False)
            fig.update_xaxes(range=[0, 1.12], title="score on unseen data (1 = perfect)")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("A model that sees only network data scores about the same as random guessing for this "
                       "task. Removing the network from the full model changes almost nothing.")

    f, g = st.columns([1.5, 1])
    with f:
        with theme.panel("Model comparison · tested on the final 20% of time"):
            html = ('<table class="cmp"><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th>'
                    '<th>Stability</th><th>Train time</th><th>Explainability</th></tr>')
            for name, m in meta["models"].items():
                html += (f'<tr class="{"win" if name == prod else ""}"><td>{name}{" ★" if name == prod else ""}</td>'
                         f'<td>{m["accuracy"]*100:.2f}%</td><td>{m["macro_f1"]:.4f}</td>'
                         f'<td>±{m["stability_std"]:.4f}</td><td>{m["train_seconds"]}s</td>'
                         f'<td>{m["interpretability"]}</td></tr>')
            sr = meta["simple_rule"]
            html += (f'<tr><td>Simple 3-line rule</td><td>{sr["accuracy"]*100:.2f}%</td><td>{sr["macro_f1"]:.4f}</td>'
                     f'<td>±0.0000</td><td>0s</td><td>Perfect — a human can read it</td></tr></table>')
            st.markdown(html, unsafe_allow_html=True)
            st.caption("★ = model running in this dashboard. Stability = how much the score wobbles across four "
                       "consecutive slices of the test period (smaller is steadier).")
    with g:
        with theme.panel(f"{prod} · confusion matrix (unseen data)"):
            cm = np.array(meta["models"][prod]["confusion"])
            fig = go.Figure(go.Heatmap(
                z=np.log10(cm + 1), x=[f"pred {l}" for l in core.LABELS], y=[f"true {l}" for l in core.LABELS],
                text=[[f"{v:,}" for v in r] for r in cm], texttemplate="%{text}", showscale=False,
                colorscale=[[0, COL["panel2"]], [1, COL["bone"]]]))
            theme.style(fig, h=250, legend=False)
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
