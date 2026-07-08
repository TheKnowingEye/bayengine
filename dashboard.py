"""Streamlit dashboard for a bayengine evaluation run.

Reads the raw eval dump (eval_full.json) and the generated final_report.md,
and shows the headline result with the judge-reliability warning front and
center when the judge failed its human-agreement check.

Run with:  streamlit run dashboard.py
Functional pass — Streamlit defaults throughout, no custom styling.
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bayengine.bayes import stopping_points
from bayengine.report import _report_from_json, infer_agreement

# Same gates the live run applies before its stopping rule may fire.
LOSS_THRESHOLD = 0.05
PROB_THRESHOLD = 0.95
MIN_TRIALS = 3


def probability_stop_point(trajectory, prob_threshold=PROB_THRESHOLD, min_trials=MIN_TRIALS):
    """First trial where P(leader wins) exceeded the threshold — computed
    from the prob_a_beats_b values the engine already logged per trial."""
    for p in trajectory:
        if p.n < min_trials:
            continue
        prob_leader = p.prob_a_beats_b if p.leader == "A" else 1.0 - p.prob_a_beats_b
        if prob_leader > prob_threshold:
            return p.n
    return None

EVAL_JSON = "eval_full.json"
FINAL_REPORT_MD = "final_report.md"

st.title("bayengine — evaluation dashboard")

if not Path(EVAL_JSON).exists():
    st.error(f"`{EVAL_JSON}` not found — run `python run_eval.py` first.")
    st.stop()

report = _report_from_json(EVAL_JSON)
agreement = infer_agreement(report)

st.caption(
    f"**{report.config_a_name}** (A) vs **{report.config_b_name}** (B) "
    f"on `{report.target_model}`, judged by `{report.judge_model}`"
)

# Plain-language verdict: one sentence a non-statistician can act on.
winner_name = report.config_a_name if report.leader == "A" else report.config_b_name
prob_leader = (
    report.final_prob_a_beats_b if report.leader == "A"
    else 1.0 - report.final_prob_a_beats_b
)
judge_failed = agreement is not None and agreement.band == "below expected agreement"
verdict = (
    f"**Prompt {report.leader} ({winner_name}) wins with "
    f"{prob_leader:.1%} confidence**, based on {report.trajectory[-1].n} "
    f"consistent judgments across {report.n_queries_judged} queries"
)
if judge_failed:
    verdict += " — but the judge's reliability check failed, so treat this cautiously."
else:
    verdict += "."
st.info(verdict)

# Judge-reliability banner — shown above everything else when the judge
# failed its own human-agreement check (PRD §4).
if judge_failed:
    st.error(
        f"⚠️ **Judge failed its reliability check.** The judge agrees with human "
        f"labels less than a second human would be expected to "
        f"(Cohen's Kappa = {agreement.kappa:.3f}, z = {agreement.z_score:+.2f} "
        f"vs the {agreement.baseline_kappa:.2f} baseline, n = {agreement.n}). "
        f"Treat the win probability below with caution."
    )

# (2) Headline metrics.
col1, col2, col3 = st.columns(3)
col1.metric("Final P(A beats B)", f"{report.final_prob_a_beats_b:.4f}")
col2.metric(
    "Winner (leader)",
    f"{report.leader} — "
    f"{report.config_a_name if report.leader == 'A' else report.config_b_name}",
)
col3.metric("Expected loss (picking leader)", f"{report.final_expected_loss_leader:.4f}")

# Posterior trajectory: mean win rate of A with the 95% CI band (Plotly,
# with explanatory hover tooltips), plus a stop-point marker that follows
# the selected stopping mode.
st.subheader("Posterior trajectory")

stop_mode = st.radio(
    "Stopping rule shown on chart",
    ["expected-loss", "probability-threshold"],
    horizontal=True,
    help=f"expected-loss stops when the risk of picking the leader drops below "
         f"{LOSS_THRESHOLD}; probability-threshold stops when P(leader wins) "
         f"exceeds {PROB_THRESHOLD:.0%}. Both markers are derived from the "
         f"per-trial values the engine already logged.",
)
if stop_mode == "expected-loss":
    stop_n = dict(stopping_points(
        report.trajectory, thresholds=[LOSS_THRESHOLD], min_trials=MIN_TRIALS
    ))[LOSS_THRESHOLD]
else:
    stop_n = probability_stop_point(report.trajectory)

ns = [p.n for p in report.trajectory]
means = [p.mean_a for p in report.trajectory]
ci_low = [p.ci95_a[0] for p in report.trajectory]
ci_high = [p.ci95_a[1] for p in report.trajectory]

BAND_HOVER = ("95% credible interval — the range we're 95% confident the true "
              "win-rate falls in<br>after %{x} judgments: %{y:.3f}<extra></extra>")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=ns, y=ci_low, mode="lines", line=dict(width=0),
    showlegend=False, name="CI lower", hovertemplate=BAND_HOVER,
))
fig.add_trace(go.Scatter(
    x=ns, y=ci_high, mode="lines", line=dict(width=0), fill="tonexty",
    name="95% credible interval", hovertemplate=BAND_HOVER,
))
fig.add_trace(go.Scatter(
    x=ns, y=means, mode="lines+markers", name=f"posterior mean ({report.config_a_name})",
    hovertemplate=("posterior mean win rate — our best single estimate of how "
                   "often A beats B<br>after %{x} judgments: %{y:.3f}<extra></extra>"),
))
if stop_n is not None:
    fig.add_trace(go.Scatter(
        x=[stop_n, stop_n], y=[0, 1], mode="lines",
        line=dict(dash="dot"), name=f"stop point ({stop_mode})",
        hovertemplate=(f"the {stop_mode} rule would stop here, "
                       "at n=%{x} judgments<extra></extra>"),
    ))
fig.update_xaxes(title="consistent judgments (Bernoulli trials)", dtick=1)
fig.update_yaxes(title="P(win) of A vs B", range=[0, 1.05])
st.plotly_chart(fig, width="stretch")

# (4) Length-bias breakdown.
st.subheader("Length-bias breakdown")
lb = report.length_bias
rows = [("Decisive judgments", str(lb.n_decisive))]
if lb.mean_len_a is not None:
    rows.append(("Mean length A (chars)", f"{lb.mean_len_a:.0f}"))
    rows.append(("Mean length B (chars)", f"{lb.mean_len_b:.0f}"))
if lb.longer_win_rate is not None:
    rows.append(("Longer response win rate", f"{lb.longer_win_rate:.1%}"))
if lb.similar_length_a_win_rate is not None:
    rows.append(("A win rate, similar lengths", f"{lb.similar_length_a_win_rate:.1%}"))
if lb.different_length_a_win_rate is not None:
    rows.append(("A win rate, different lengths", f"{lb.different_length_a_win_rate:.1%}"))
st.table(pd.DataFrame(rows, columns=["Check", "Value"]))

# Full generated report for reference.
if Path(FINAL_REPORT_MD).exists():
    with st.expander("Full markdown report"):
        st.markdown(Path(FINAL_REPORT_MD).read_text(encoding="utf-8"))
