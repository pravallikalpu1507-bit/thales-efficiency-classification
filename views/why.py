"""views/why.py - explain one prediction in plain words."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
import theme
from theme import COL


def decision_map(df, row, fig_h=360):
    sample = df.sample(5000, random_state=1)
    fig = go.Figure()
    # the three zones the data follows
    zones = [(0, 5, 50, 200, "Low"), (5, 15, 50, 500, "Low"), (0, 5, 200, 500, "Medium"),
             (0, 2, 400, 500, "High")]
    for x0, x1, y0, y1, lab in zones:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, layer="below", line=dict(width=0),
                      fillcolor=theme.rgba(COL[lab], 0.10))
    for lab in ("Low", "Medium", "High"):
        s = sample[sample.Efficiency_Status == lab]
        fig.add_trace(go.Scattergl(x=s[core.E], y=s[core.S], mode="markers", name=lab,
                                   marker=dict(size=3.5, color=COL[lab], opacity=0.5),
                                   hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[row[core.E]], y=[row[core.S]], mode="markers", name="This reading",
        marker=dict(symbol="star", size=20, color=COL["bone"], line=dict(width=2, color="#0F100E")),
        hovertemplate="error %{x:.1f}% · speed %{y:.0f}/hr<extra>this reading</extra>"))
    theme.style(fig, h=fig_h)
    fig.update_xaxes(title="Error rate (%)", range=[0, 15])
    fig.update_yaxes(title="Production speed (units/hr)", range=[50, 500])
    return fig


def render(ctx):
    df, meta = ctx.df, ctx.meta
    mid = core.focus_machine(ctx.pick)
    snap = core.snapshot(df, st.session_state.get("cursor_val", core.default_cursor(meta)))
    if pd.isna(snap.loc[mid].Pred_Label):
        st.info("This machine has no reading at the chosen time. Move the time cursor on the Floor page.")
        return
    row_df = snap.loc[[mid]].reset_index()
    row = row_df.iloc[0]
    cls = core.LABELS.index(row.Pred_Label)
    contrib = core.explain(row_df, cls)

    st.markdown(f'<div class="eyebrow">EXPLAINING MACHINE {mid:02d} · READING OF {row.Datetime:%d %b %Y %H:%M}</div>',
                unsafe_allow_html=True)
    top = contrib.sort_values(ascending=False)
    drivers = [core.HUMAN[c][0].lower() for c in top.index[:2] if top[c] > 1]
    why = (f"Mainly because of its {' and '.join(drivers)}." if drivers
           else "No single metric dominates this decision.")
    lines = "".join(
        f'<div style="margin:.3rem 0"><span style="color:{COL["High"] if k == "great" else COL["Medium"] if k == "ok" else COL["Low"]}">'
        f'{"●"}</span> {t}</div>' for k, t in core.rule_lines(row))

    a, b = st.columns([1, 1.25])
    with a:
        st.markdown(
            f'<div class="card"><h4>Verdict</h4><div style="display:flex;align-items:center;gap:1rem">'
            f'{theme.chip(row.Pred_Label, solid=True)}<span class="big" style="font-size:2.6rem">'
            f'{row.Confidence*100:.1f}%</span><span class="mute">sure</span></div>'
            f'<p style="margin:.8rem 0 .4rem 0;font-size:1.02rem">{why}</p>{lines}</div>',
            unsafe_allow_html=True)

        st.markdown('<div class="card"><h4>The rule the factory data follows</h4><div class="rule">'
                    f'<b style="background:{COL["Low"]}">LOW</b>errors above 5% <u>or</u> speed ≤ 200 /hr<br>'
                    f'<b style="background:{COL["High"]}">HIGH</b>errors ≤ 2% <u>and</u> speed above 400 /hr<br>'
                    f'<b style="background:{COL["Medium"]}">MEDIUM</b>everything else</div></div>',
                    unsafe_allow_html=True)
    with b:
        with theme.panel(f"What pushed the model toward “{row.Pred_Label}”"):
            sel = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:8]).iloc[::-1]
            fig = go.Figure(go.Bar(
                x=sel.values, y=[f"{core.HUMAN[c][0]} = {core.fmt(c, row[c])}" for c in sel.index],
                orientation="h", marker_color=[COL[row.Pred_Label] if v >= 0 else COL["mute"] for v in sel.values],
                text=[f"{v:+.1f}" for v in sel.values], textposition="outside", cliponaxis=False))
            theme.style(fig, h=330, legend=False)
            lo, hi = min(0, sel.min()), max(0, sel.max())
            fig.update_xaxes(title="points added (+) / removed (−)", zeroline=True,
                             range=[lo - 0.12 * (hi - lo) - 2, hi + 0.18 * (hi - lo) + 2])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("Computed with SHAP: each bar is how many percentage points that metric added to, or "
                       "took from, the chance of this label.")

    c, e = st.columns([1.25, 1])
    with c:
        with theme.panel("Decision map · where this reading sits"):
            st.plotly_chart(decision_map(df, row), width="stretch", config={"displayModeBar": False})
            st.caption("Each dot is a real reading (5,000 shown). Shaded zones are the three label regions.")
    with e:
        with theme.panel("Across all readings · what matters overall"):
            imp = pd.Series(meta["importance"]).sort_values(ascending=False).head(8).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp.values * 100, y=[core.HUMAN[c][0] for c in imp.index], orientation="h",
                                   marker_color=[COL["bone"] if v > 0.1 else COL["edge"] for v in imp.values],
                                   text=[f"{v*100:.1f}%" for v in imp.values], textposition="outside", cliponaxis=False))
            theme.style(fig, h=330, legend=False)
            fig.update_xaxes(title="share of the model's decisions (%)", range=[0, max(imp.values * 100) * 1.2])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            top2 = imp.values[-2:].sum() * 100
            st.caption(f"Two metrics do about {top2:.0f}% of the work. Everything else — including every network "
                       "metric — is close to noise.")
