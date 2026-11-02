"""views/whatif.py - change the numbers, watch the verdict change, get a recommendation."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
import theme
from features import add_row_features
from theme import COL

KEY = lambda c: f"wi_{c}"
STEPS = {core.E: 0.1, core.S: 1.0}


def _apply(e=None, s=None):
    """Button callback: push recommended values into the sliders."""
    if e is not None:
        st.session_state[KEY(core.E)] = round(float(e), 1)
    if s is not None:
        st.session_state[KEY(core.S)] = float(round(s))


def _reset(base):
    for c in core.SLIDERS:
        st.session_state[KEY(c)] = float(base[c].iloc[0])
    st.session_state["wi_mode"] = base.Operation_Mode.iloc[0]


def render(ctx):
    df, meta = ctx.df, ctx.meta
    rng = meta["ranges"]
    mid = core.focus_machine(ctx.pick)
    snap = core.snapshot(df, st.session_state.get("cursor_val", core.default_cursor(meta)))
    if pd.isna(snap.loc[mid].Pred_Label):
        st.info("This machine has no reading at the chosen time. Move the time cursor on the Floor page.")
        return
    base = snap.loc[[mid]].reset_index()
    base_id = f"{mid}|{base.Datetime.iloc[0]}"
    if st.session_state.get("wi_base") != base_id:
        st.session_state.wi_base = base_id
        _reset(base)

    st.markdown(f'<div class="eyebrow">WHAT-IF LAB · STARTING FROM MACHINE {mid:02d} · '
                f'{base.Datetime.iloc[0]:%d %b %Y %H:%M}</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.5])

    with left:
        with theme.panel("Metric sensitivity sliders"):
            cur = base.copy()
            for c in core.SLIDERS:
                lo, hi = rng[c]["min"], rng[c]["max"]
                v0 = float(np.clip(base[c].iloc[0], lo, hi))
                step = STEPS.get(c, round((hi - lo) / 200, 3))
                start = {} if KEY(c) in st.session_state else {"value": v0}
                cur[c] = st.slider(core.HUMAN[c][0] + core.HUMAN[c][1], lo, hi, step=step, key=KEY(c), **start)
            start = {} if "wi_mode" in st.session_state else {"index": core.MODES.index(base.Operation_Mode.iloc[0])}
            mode = st.selectbox("Operation mode", core.MODES, key="wi_mode", **start)
            cur["Operation_Mode"] = mode
            st.button("Reset to the real reading", on_click=_reset, args=(base,), width="stretch")

    cur = add_row_features(cur)
    p = core.predict_proba(cur)[0]
    cls = int(p.argmax())
    label = core.LABELS[cls]
    p0 = core.predict_proba(base)[0]
    label0 = core.LABELS[int(p0.argmax())]
    borderline = p.max() < ctx.thr

    with right:
        changed = (label != label0)
        note = (f'<span class="mute">was {theme.chip(label0)} → now {theme.chip(label, True)}</span>' if changed
                else f'<span class="mute">same as the real reading ({label0})</span>')
        flag = ('<span class="badge warn">borderline — verify</span>' if borderline else "")
        st.markdown(
            f'<div class="card"><h4>Live verdict</h4><div style="display:flex;gap:1.2rem;align-items:center;'
            f'flex-wrap:wrap">{theme.chip(label, True)}<span class="big" style="font-size:3rem">'
            f'{p.max()*100:.1f}%</span>{flag}</div><div style="margin:.5rem 0 .8rem 0">{note}</div>'
            f'{theme.prob_bars(p[0], p[1], p[2])}</div>', unsafe_allow_html=True)

        # ---- recommendations
        now, rec = core.recommend(cur)
        with theme.panel("How to do better · smallest change that works"):
            if now == 2:
                st.markdown("This machine is already **High**. Keep error rate at 2% or below and speed above "
                            "400 units/hr.")
            for target, opts in rec.items():
                st.markdown(f'<div style="margin:.6rem 0 .2rem 0">To reach {theme.chip(target)}</div>',
                            unsafe_allow_html=True)
                if not opts:
                    st.caption("Not reachable by changing errors or speed alone.")
                e0, s0 = float(cur[core.E].iloc[0]), float(cur[core.S].iloc[0])
                for key, name in (("errors_only", "Fix errors only"), ("speed_only", "Raise speed only"),
                                  ("combined", "Best mix")):
                    if key not in opts:
                        continue
                    e1, s1 = opts[key]
                    parts = []
                    if abs(e1 - e0) > 0.05:
                        parts.append(f"error rate {e0:.1f}% → <b>{e1:.1f}%</b>")
                    if abs(s1 - s0) > 0.5:
                        parts.append(f"speed {s0:.0f} → <b>{s1:.0f}</b> /hr")
                    c1, c2 = st.columns([4, 1.2])
                    c1.markdown(f'<span class="mute mono" style="font-size:.74rem">{name.upper()}</span><br>'
                                + " · ".join(parts), unsafe_allow_html=True)
                    c2.button("Apply", key=f"apply_{target}_{key}", on_click=_apply, args=(e1, s1),
                              width="stretch")

    a, b = st.columns([1.2, 1])
    with a:
        with theme.panel("Decision landscape · error rate × speed"):
            es, ss, P = core.grid_landscape(cur, 61, 61)
            z = P.argmax(2)
            fig = go.Figure(go.Heatmap(
                x=es, y=ss, z=z, zmin=0, zmax=2, showscale=False, opacity=0.78,
                colorscale=[[0, COL["Low"]], [0.33, COL["Low"]], [0.34, COL["Medium"]], [0.66, COL["Medium"]],
                            [0.67, COL["High"]], [1, COL["High"]]],
                hovertemplate="error %{x:.1f}% · speed %{y:.0f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[float(base[core.E].iloc[0])], y=[float(base[core.S].iloc[0])],
                                     mode="markers", name="real reading",
                                     marker=dict(symbol="circle-open", size=15, line=dict(width=2.5, color="#0F100E"))))
            fig.add_trace(go.Scatter(x=[float(cur[core.E].iloc[0])], y=[float(cur[core.S].iloc[0])],
                                     mode="markers", name="your what-if",
                                     marker=dict(symbol="star", size=20, color=COL["bone"],
                                                 line=dict(width=2, color="#0F100E"))))
            theme.style(fig, h=360)
            fig.update_xaxes(title="Error rate (%)")
            fig.update_yaxes(title="Production speed (units/hr)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with b:
        with theme.panel("Sensitivity · how far until the label flips?"):
            fd = core.flip_distances(cur, rng).sort_values("pct")
            fig = go.Figure(go.Bar(
                y=[core.HUMAN[c][0] for c in fd.col], x=fd.pct, orientation="h",
                marker_color=[COL["bone"] if f else COL["edge"] for f in fd.flips],
                text=[f"{v:.0f}%" if f else "never" for v, f in zip(fd.pct, fd.flips)], textposition="outside", cliponaxis=False))
            theme.style(fig, h=360, legend=False)
            fig.update_xaxes(title="move needed, as % of the metric's full range", range=[0, 118])
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("Short bar = very sensitive. “Never” = no value of that metric alone changes the label.")
