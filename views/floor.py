"""views/floor.py - the factory floor: 50 machines as clickable tiles + live replay."""
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
import theme
from theme import COL

RANK = {"Low": 0, "Medium": 1, "High": 2}
DETAIL_COLS = ["Error_Rate_%", "Production_Speed_units_per_hr", "Quality_Control_Defect_Rate_%",
               "Temperature_C", "Power_Consumption_kW", "Network_Latency_ms"]


def _go_to(view):
    st.session_state.view = view
    st.rerun()  # full-app rerun so the chosen page opens


def _fig(snap, ctx, sel):
    ids = np.arange(1, 51)
    x, y = (ids - 1) % 10, 4 - (ids - 1) // 10
    colors, txt, hover, border = [], [], [], []
    for mid, r in snap.iterrows():
        if pd.isna(r.Pred_Label):
            colors.append(COL["edge"]); txt.append(COL["mute"])
            hover.append(f"Machine {mid}: no recent reading"); border.append(False); continue
        dim = (r.Operation_Mode not in ctx.modes) or (r.Net_Band not in ctx.bands)
        colors.append(theme.rgba(COL[r.Pred_Label], 0.14 if dim else 0.95))
        txt.append(COL["mute"] if dim else "#0F100E")
        border.append(bool(r.Confidence < ctx.thr) and not dim)
        hover.append(f"<b>Machine {mid}</b><br>{r.Pred_Label.upper()} · {r.Confidence*100:.1f}% sure"
                     f"<br>{r.Operation_Mode} · network {r.Net_Band}"
                     f"<br>errors {r[core.E]:.1f}% · speed {r[core.S]:.0f}/hr")
    labels = [("" if pd.isna(l) else theme.GLYPH[l]) for l in snap.Pred_Label]
    text = [f"<b>{i:02d}</b><br>{g}" for i, g in zip(ids, labels)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers+text", text=text, hovertext=hover, hoverinfo="text",
        textfont=dict(family="IBM Plex Mono, monospace", size=11, color=txt),
        marker=dict(symbol="square", size=50, color=colors, line=dict(width=0)),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        showlegend=False))
    b = np.array(border)
    if b.any():
        fig.add_trace(go.Scatter(x=x[b], y=y[b], mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(symbol="square-open", size=57, color=COL["text"],
                                             line=dict(width=1.6, color=COL["text"]))))
    if sel is not None:
        fig.add_trace(go.Scatter(x=[x[sel - 1]], y=[y[sel - 1]], mode="markers", hoverinfo="skip",
                                 showlegend=False,
                                 marker=dict(symbol="square-open", size=64, color=COL["bone"],
                                             line=dict(width=3, color=COL["bone"]))))
    theme.style(fig, h=340, legend=False)
    fig.update_xaxes(visible=False, range=[-0.7, 9.7], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-0.7, 4.7], fixedrange=True)
    fig.update_layout(margin=dict(l=0, r=0, t=4, b=0), clickmode="event+select", dragmode="pan")
    return fig


def _events(df, cur):
    i1 = int(df["Datetime"].searchsorted(pd.Timestamp(cur), side="right"))
    i0 = int(df["Datetime"].searchsorted(pd.Timestamp(cur) - pd.Timedelta(hours=12)))
    ev = df.iloc[i0:i1]
    ev = ev[ev.Changed].tail(9).iloc[::-1]
    if ev.empty:
        return '<div class="log">No status changes in the last 12 hours.</div>'
    lines = []
    for _, r in ev.iterrows():
        up = RANK[r.Pred_Label] > RANK[r.Prev_Label]
        arrow = f'<span style="color:{COL["High"] if up else COL["Low"]}">{"▲" if up else "▼"}</span>'
        lines.append(f'<b>M{int(r.Machine_ID):02d}</b> {arrow} {r.Prev_Label} → '
                     f'<span style="color:{COL[r.Pred_Label]}">{r.Pred_Label}</span>'
                     f' · {r.Datetime:%d %b %H:%M}')
    return '<div class="log">' + "<br>".join(lines) + "</div>"


def _detail(df, snap, mid, cur, ctx):
    r = snap.loc[mid]
    if pd.isna(r.Pred_Label):
        st.markdown('<div class="card"><h4>Machine</h4>No reading yet at this time.</div>',
                    unsafe_allow_html=True)
        return
    held = r.Split == "test"
    border = r.Confidence < ctx.thr
    badges = (f'<span class="badge">{"unseen by model" if held else "seen in training"}</span>'
              + ('<span class="badge warn">borderline — verify</span>' if border else ""))
    truth_ok = r.Efficiency_Status == r.Pred_Label
    med = snap[DETAIL_COLS].median()
    rows = ""
    for c in DETAIL_COLS:
        d = r[c] - med[c]
        name = core.HUMAN[c][0]
        rows += (f'<div class="barlab" style="margin:.25rem 0"><span>{name}</span>'
                 f'<span style="color:{COL["text"]}">{core.fmt(c, r[c])} '
                 f'<span class="mute">({"+" if d >= 0 else "−"}{abs(d):.1f} vs fleet)</span></span></div>')
    hist = df.loc[df.Machine_ID.eq(mid) & (df.Datetime <= pd.Timestamp(cur))].tail(36)
    ribbon = "".join(f'<i style="--c:{COL[l]}" title="{t:%d %b %H:%M} {l}"></i>'
                     for l, t in zip(hist.Pred_Label, hist.Datetime))
    st.markdown(
        f'<div class="card"><div class="eyebrow">MACHINE</div>'
        f'<div style="display:flex;align-items:baseline;gap:1rem">'
        f'<div class="big">{mid:02d}</div>{theme.chip(r.Pred_Label, solid=True)}</div>'
        f'<div style="margin:.4rem 0 .9rem 0">{badges}</div>'
        f'{theme.prob_bars(r.P_Low, r.P_Medium, r.P_High)}'
        f'<div class="mute" style="font-size:.78rem;margin:.2rem 0 .7rem 0">'
        f'reading from {r.Datetime:%d %b %Y, %H:%M} · ground truth: <b style="color:{COL[r.Efficiency_Status]}">'
        f'{r.Efficiency_Status}</b> {"✓" if truth_ok else "✗"}</div>'
        f'{rows}'
        f'<div class="eyebrow" style="margin-top:.9rem">LAST {len(hist)} READINGS</div>'
        f'<div class="ribbon" style="margin-top:.35rem">{ribbon}</div></div>',
        unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    if b1.button("Why this label →", width="stretch", key="go_why"):
        _go_to("Why")
    if b2.button("Try what-if →", width="stretch", key="go_wi"):
        _go_to("What-if lab")


def render(ctx):
    df, meta = ctx.df, ctx.meta
    t0, t1 = df.Datetime.min().to_pydatetime(), df.Datetime.max().to_pydatetime()
    st.session_state.setdefault("cursor_val", core.default_cursor(meta))
    st.session_state.setdefault("play", False)

    c1, c2, c3 = st.columns([1, 1.1, 4])
    c1.toggle("▶ Live replay", key="play")
    c2.selectbox("Replay speed", [1, 3, 12], index=1, key="speed_h",
                 format_func=lambda h: f"{h} h per second", label_visibility="collapsed")
    c3.caption("Replay walks through the factory's history. Click any tile to inspect a machine. "
               "White frame = the model is unsure (below your confidence threshold).")

    run_every = 1.0 if st.session_state.play else None

    @st.fragment(run_every=run_every)
    def live():
        if st.session_state.play:
            nxt = st.session_state.cursor_val + timedelta(hours=st.session_state.speed_h)
            st.session_state.cursor_val = t0 + timedelta(days=1) if nxt > t1 else nxt
        cur = st.slider("Time", t0, t1, value=st.session_state.cursor_val, step=timedelta(hours=1),
                        format="ddd D MMM, HH:mm", label_visibility="collapsed")
        st.session_state.cursor_val = cur
        snap = core.snapshot(df, cur)
        have = snap.dropna(subset=["Pred_Label"])
        nH, nM, nL = [(have.Pred_Label == k).sum() for k in ("High", "Medium", "Low")]
        modal = have.Pred_Label.value_counts().idxmax() if len(have) else "—"
        idx = (nH + 0.5 * nM) / max(len(have), 1) * 100
        top = max(meta["importance"], key=meta["importance"].get)

        k = st.columns(4)
        k[0].markdown(theme.kpi("Fleet efficiency class", modal.upper(),
                                f"{nH} high · {nM} medium · {nL} low", COL.get(modal)),
                      unsafe_allow_html=True)
        k[1].markdown(theme.kpi("Prediction confidence", f"{have.Confidence.mean()*100:.1f}%",
                                f"{int((have.Confidence < ctx.thr).sum())} borderline machine(s)"),
                      unsafe_allow_html=True)
        k[2].markdown(theme.kpi("Biggest driver", core.HUMAN[top][0],
                                f"{meta['importance'][top]*100:.0f}% of the model's decisions"),
                      unsafe_allow_html=True)
        k[3].markdown(theme.kpi("Efficiency index", f"{idx:.0f}",
                                "0 = every machine Low · 100 = every machine High"),
                      unsafe_allow_html=True)
        st.write("")

        mid = core.focus_machine(ctx.pick)
        left, right = st.columns([1.6, 1])
        with left:
            ev = st.plotly_chart(_fig(snap, ctx, mid), key=f"floor_{st.session_state.get('floor_n', 0)}", on_select="rerun",
                                 selection_mode="points", width="stretch",
                                 config={"displayModeBar": False})
            pts = (ev.selection.points if ev and ev.selection else []) or []
            if pts and pts[0].get("curve_number", 0) == 0:
                st.session_state.floor_sel = int(pts[0]["point_index"]) + 1
                # new chart key = selection cleared, so the NEXT click is a fresh selection
                st.session_state.floor_n = st.session_state.get("floor_n", 0) + 1
                st.rerun(scope="fragment")
            st.markdown('<div class="card"><h4>Status changes · last 12 h</h4>'
                        + _events(df, cur) + "</div>", unsafe_allow_html=True)
        with right:
            _detail(df, snap, mid, cur, ctx)

    live()
