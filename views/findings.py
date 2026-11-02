"""views/findings.py - the executive briefing, written from the live numbers."""
import streamlit as st

import core
import theme
from theme import COL


def _finding(n, color, title, body):
    st.markdown(f'<div class="finding" style="--c:{color}"><div class="n">FINDING {n}</div>'
                f'<h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)


def render(ctx):
    m = ctx.meta
    prod = m["production_model"]
    pm = m["models"][prod]
    ab = m["ablation"]
    sh = m["label_share"]
    cf = m["confidence"]
    top = sorted(m["importance"], key=m["importance"].get, reverse=True)[:2]

    st.markdown(
        f'<div class="eyebrow">EXECUTIVE BRIEFING</div>'
        f'<h2 style="margin:.2rem 0 1.2rem 0">What this system found</h2>', unsafe_allow_html=True)

    a, b = st.columns([1.6, 1])
    with a:
        _finding(1, COL["High"], "It classifies efficiency correctly in real time",
                 f"Trained on the first 80% of {m['rows']:,} readings and tested on the last 20% "
                 f"(data the model never saw), {prod} gets {pm['accuracy']*100:.2f}% accuracy and a macro-F1 "
                 f"of {pm['macro_f1']:.3f} — a near-perfect score is expected here, because the labels follow a "
                 "simple rule (Finding 2). Every prediction ships with a confidence score.")
        _finding(2, COL["Medium"], "Two numbers decide efficiency: error rate and production speed",
                 f"{core.HUMAN[top[0]][0]} and {core.HUMAN[top[1]][0].lower()} account for nearly all of the "
                 f"model's decisions. In this dataset the label follows a simple rule — and a three-line rule "
                 f"scores {m['simple_rule']['accuracy']*100:.1f}%, as well as the AI model.")
        _finding(3, COL["Low"], "6G network quality did not influence efficiency here",
                 f"A model that sees only network data scores {ab['Network only']['macro_f1']:.2f}; adding the network "
                 f"to everything else leaves the score at {ab['Everything']['macro_f1']:.3f} versus "
                 f"{ab['Everything except network']['macro_f1']:.3f} without it — no gain. Network health should still be monitored, but this data gives "
                 "no evidence that it drives output efficiency.")
        _finding(4, COL["bone"], "Where the AI adds value beyond the rule",
                 f"It tells operators how sure it is (only {cf['share_below_90']*100:.2f}% of unseen predictions fall "
                 "below 90% confidence — those are flagged as borderline), explains each verdict, and recommends the "
                 "smallest change that lifts a machine to the next level, with a what-if lab to try it.")
    with b:
        st.markdown('<div class="card"><h4>Recommendations</h4>'
                    '<div style="line-height:1.75">'
                    '① Treat <b>error rate ≤ 2%</b> and <b>speed &gt; 400 /hr</b> as the targets for “High”.<br>'
                    '② Alert operators on <b>borderline</b> readings, not only on Low.<br>'
                    '③ Do not spend effort tuning the network <i>for efficiency</i> on this evidence.<br>'
                    '④ Validate on real plant data before deployment — see limitations.</div></div>',
                    unsafe_allow_html=True)
        st.markdown(
            '<div class="card"><h4>Limitations — read before trusting</h4><div style="line-height:1.7;color:#C9C6B8">'
            f'• Only {sh["High"]*100:.0f}% of readings are High, so High is the hardest class to study.<br>'
            '• The data looks machine-generated: the label follows exact thresholds and most metrics are '
            'evenly random. Real factories are messier.<br>'
            '• A machine\'s label changes between consecutive readings about a third of the time, so this '
            'system classifies the <i>current</i> state; it does not forecast the next one.</div></div>',
            unsafe_allow_html=True)
