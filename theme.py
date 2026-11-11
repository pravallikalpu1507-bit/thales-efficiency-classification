"""
theme.py - everything about how the dashboard LOOKS.

Idea: a factory control room. Near-black warm background, bone-white text,
and only three "signal" colours (ember = Low, amber = Medium, green = High)
so the eye goes straight to what matters.
"""
import streamlit as st

COL = dict(
    bg="#0F100E", panel="#171814", panel2="#1E1F1A", edge="#2B2C26",
    text="#ECE9DF", mute="#8F8C7F", bone="#E4DFCB",
    Low="#FF5B3A", Medium="#F5B83D", High="#6CE5A0",
)
GLYPH = {"Low": "L", "Medium": "M", "High": "H"}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{--bg:#0F100E;--panel:#171814;--panel2:#1E1F1A;--edge:#2B2C26;--text:#ECE9DF;--mute:#8F8C7F;--bone:#E4DFCB;
--low:#FF5B3A;--med:#F5B83D;--high:#6CE5A0;}
.stApp,.stApp p,.stApp label,.stApp li,.stApp input,.stApp textarea,.stApp button,.stApp [data-baseweb]{font-family:'IBM Plex Sans',system-ui,sans-serif;}
[data-testid="stIconMaterial"],.material-symbols-rounded,.material-icons{font-family:'Material Symbols Rounded','Material Icons'!important;}
.stApp{background:var(--bg);}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stAppDeployButton"],[data-testid="stMainMenu"],[data-testid="stToolbarActions"]{display:none!important;}
[data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapseButton"] button{color:#E4DFCB!important;}
[data-testid="stExpandSidebarButton"] span,[data-testid="stSidebarCollapseButton"] span{color:#E4DFCB!important;}
[data-testid="stExpandSidebarButton"]{background:#1E1F1A!important;border:1px solid #2B2C26!important;border-radius:4px!important;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1500px;}
h1,h2,h3,h4{font-family:'Barlow Condensed',sans-serif!important;letter-spacing:.03em;text-transform:uppercase;font-weight:600!important;}
[data-testid="stSidebar"]{background:#0B0C0A;border-right:1px solid var(--edge);}
[data-testid="stSidebar"] h3{font-size:1.05rem;color:var(--mute);}

/* masthead */
.mast{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:1px solid var(--edge);padding-bottom:.9rem;margin-bottom:1rem;}
.eyebrow{font-family:'IBM Plex Mono',monospace;font-size:.72rem;letter-spacing:.22em;color:var(--mute);}
.mast h1{font-size:3.1rem;line-height:.95;margin:.25rem 0 0 0;padding:0;font-weight:700!important;}
.mast h1 b{color:var(--med);font-weight:700;}
.mast .sub{color:var(--mute);font-size:.92rem;margin-top:.35rem;max-width:46rem;}
.mast .stamp{font-family:'IBM Plex Mono',monospace;font-size:.78rem;color:var(--mute);text-align:right;line-height:1.6;}
.mast .stamp span{color:var(--bone);}

/* nav (segmented control) */
[data-testid="stSegmentedControl"] button{font-family:'IBM Plex Mono',monospace;text-transform:uppercase;letter-spacing:.12em;font-size:.75rem;}

/* cards */
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--panel);border:1px solid var(--edge)!important;border-radius:6px;}
.ph{font-family:'Barlow Condensed',sans-serif;font-weight:600;letter-spacing:.03em;text-transform:uppercase;font-size:1.05rem;color:var(--mute);margin:0 0 .3rem 0;}
.card{background:var(--panel);border:1px solid var(--edge);border-radius:6px;padding:1rem 1.1rem;margin-bottom:.8rem;}
.card h4{margin:0 0 .55rem 0;font-size:1.05rem;color:var(--mute);}
.kpi{background:var(--panel);border:1px solid var(--edge);border-left:3px solid var(--c,var(--bone));border-radius:4px;padding:.7rem .95rem;}
.kpi .k{font-family:'IBM Plex Mono',monospace;font-size:.68rem;letter-spacing:.16em;color:var(--mute);text-transform:uppercase;}
.kpi .v{font-family:'Barlow Condensed',sans-serif;font-size:2.35rem;font-weight:600;line-height:1.05;color:var(--text);}
.kpi .s{font-size:.8rem;color:var(--mute);}
.chip{display:inline-block;font-family:'Barlow Condensed',sans-serif;font-weight:700;letter-spacing:.12em;text-transform:uppercase;
border:1.5px solid var(--c);color:var(--c);padding:.05rem .6rem;border-radius:3px;font-size:1.05rem;}
.chip.solid{background:var(--c);color:#0F100E;}
.badge{font-family:'IBM Plex Mono',monospace;font-size:.68rem;letter-spacing:.1em;border:1px solid var(--edge);color:var(--mute);padding:.1rem .45rem;border-radius:3px;margin-left:.4rem;text-transform:uppercase;}
.badge.warn{border-color:var(--med);color:var(--med);}
.big{font-family:'Barlow Condensed',sans-serif;font-size:4.2rem;font-weight:600;line-height:.9;}
.mono{font-family:'IBM Plex Mono',monospace;}
.mute{color:var(--mute);}
.bar{height:9px;background:var(--panel2);border-radius:2px;overflow:hidden;margin:.15rem 0 .55rem 0;}
.bar>i{display:block;height:100%;background:var(--c);}
.barlab{display:flex;justify-content:space-between;font-family:'IBM Plex Mono',monospace;font-size:.74rem;color:var(--mute);}
.log{font-family:'IBM Plex Mono',monospace;font-size:.76rem;line-height:1.9;color:var(--mute);}
.log b{color:var(--text);font-weight:500;}
.ribbon{display:flex;gap:3px;flex-wrap:wrap;}
.ribbon i{width:14px;height:22px;border-radius:2px;background:var(--c);display:block;}
.rule{font-family:'IBM Plex Mono',monospace;font-size:.82rem;line-height:2;}
.rule b{padding:.1rem .45rem;border-radius:3px;color:#0F100E;margin-right:.5rem;font-weight:500;}
table.cmp{width:100%;border-collapse:collapse;font-family:'IBM Plex Mono',monospace;font-size:.78rem;}
table.cmp th{text-align:left;color:var(--mute);font-weight:400;border-bottom:1px solid var(--edge);padding:.4rem .5rem;letter-spacing:.08em;text-transform:uppercase;font-size:.68rem;}
table.cmp td{padding:.5rem;border-bottom:1px solid var(--edge);}
table.cmp tr.win td{color:var(--high);}
.finding{border-left:3px solid var(--c);padding:.2rem 0 .2rem 1rem;margin:0 0 1.2rem 0;}
.finding .n{font-family:'IBM Plex Mono',monospace;font-size:.7rem;letter-spacing:.2em;color:var(--mute);}
.finding h3{margin:.1rem 0 .3rem 0;font-size:1.5rem;}
.finding p{color:#C9C6B8;margin:0;max-width:52rem;}
"""


def inject():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def style(fig, h=340, legend=True):
    """Give every Plotly chart the same control-room look."""
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono, monospace", size=12, color=COL["text"]),
        margin=dict(l=8, r=8, t=28, b=8), showlegend=legend,
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor=COL["panel2"], bordercolor=COL["edge"],
                        font=dict(family="IBM Plex Mono, monospace", color=COL["text"])),
    )
    fig.update_xaxes(gridcolor=COL["edge"], zerolinecolor=COL["edge"], linecolor=COL["edge"],
                     tickfont=dict(color=COL["mute"]))
    fig.update_yaxes(gridcolor=COL["edge"], zerolinecolor=COL["edge"], linecolor=COL["edge"],
                     tickfont=dict(color=COL["mute"]))
    return fig


def chip(label, solid=False):
    c = COL.get(label, COL["bone"])
    return f'<span class="chip{" solid" if solid else ""}" style="--c:{c}">{label}</span>'


def kpi(label, value, sub="", color=None):
    c = color or COL["bone"]
    return (f'<div class="kpi" style="--c:{c}"><div class="k">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def prob_bars(p_low, p_med, p_high):
    out = ""
    for lab, p in (("High", p_high), ("Medium", p_med), ("Low", p_low)):
        out += (f'<div class="barlab"><span>{lab.upper()}</span><span>{p*100:.1f}%</span></div>'
                f'<div class="bar" style="--c:{COL[lab]}"><i style="width:{p*100:.1f}%"></i></div>')
    return out


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def panel(title):
    """A bordered box with a heading; use as:  with theme.panel("Title"): ..."""
    box = st.container(border=True)
    box.markdown(f'<div class="ph">{title}</div>', unsafe_allow_html=True)
    return box
