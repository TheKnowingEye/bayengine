"""Streamlit dashboard for bayengine.

Two modes (tabs):
  * Saved run  — view the artifacts of an existing run (eval_full.json).
  * New evaluation — enter two prompts, upload queries, and run the real
    harness -> judge -> engine pipeline from the browser, with live progress
    via the runner's on_judgment callback, then the same report view.

Set BAYENGINE_FAKE_LLM=1 to run the pipeline with the offline fake clients
(used by the AppTest integration tests — no network, no keys needed).

Run with:  streamlit run dashboard.py
"""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bayengine.bayes import BetaBinomialEngine, StopMode, stopping_points
from bayengine.fakes import (
    FAKE_JUDGE_MODEL,
    FAKE_TARGET_MODEL,
    FakeJudgeClient,
    FakeTargetClient,
)
from bayengine.harness import PromptConfig, TestHarness
from bayengine.judge import PairwiseJudge
from bayengine.llm import AnthropicClient, OpenAICompatClient
from bayengine.report import _report_from_json, infer_agreement
from bayengine.runner import SequentialEvaluation
from run_eval import load_dotenv

EVAL_JSON = "eval_full.json"
FINAL_REPORT_MD = "final_report.md"

# Same gates the CLI run applies before its stopping rule may fire.
LOSS_THRESHOLD = 0.05
PROB_THRESHOLD = 0.95
MIN_TRIALS = 3

DEFAULT_PROMPT_A = ("You are a helpful coding assistant. Explain your reasoning "
                    "before giving code, and mention edge cases the user should watch for.")
DEFAULT_PROMPT_B = ("You are a helpful coding assistant. Give clear, direct answers "
                    "with working code, and briefly note any important caveats.")
DEFAULT_QUERIES = [
    "How do I revert my last git commit without losing the changes?",
    "Explain the difference between a process and a thread.",
    "What are the tradeoffs between SQL and NoSQL databases for a new web app?",
    "How can I make my Python script that processes a 2GB CSV file faster?",
    "My laptop battery drains fast even when idle. What should I check?",
]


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


def trajectory_figure(trajectory, config_a_name: str, stop_n, stop_mode: str) -> go.Figure:
    """Plotly figure: posterior mean + 95% CI band + stop-point marker."""
    ns = [p.n for p in trajectory]
    means = [p.mean_a for p in trajectory]
    ci_low = [p.ci95_a[0] for p in trajectory]
    ci_high = [p.ci95_a[1] for p in trajectory]

    band_hover = ("95% credible interval — the range we're 95% confident the true "
                  "win-rate falls in<br>after %{x} judgments: %{y:.3f}<extra></extra>")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ns, y=ci_low, mode="lines", line=dict(width=0),
        showlegend=False, name="CI lower", hovertemplate=band_hover,
    ))
    fig.add_trace(go.Scatter(
        x=ns, y=ci_high, mode="lines", line=dict(width=0), fill="tonexty",
        name="95% credible interval", hovertemplate=band_hover,
    ))
    fig.add_trace(go.Scatter(
        x=ns, y=means, mode="lines+markers", name=f"posterior mean ({config_a_name})",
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
    return fig


def render_report_view(report, agreement, key_prefix: str) -> None:
    """The full report view — shared by both tabs. key_prefix keeps widget
    IDs unique when both tabs render it in the same session."""
    st.caption(
        f"**{report.config_a_name}** (A) vs **{report.config_b_name}** (B) "
        f"on `{report.target_model}`, judged by `{report.judge_model}`"
    )

    if not report.trajectory:
        st.warning(
            "No consistent judgments — every pair was flagged as position-biased, "
            "so there is no posterior to report."
        )
        return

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
    verdict += (" — but the judge's reliability check failed, so treat this cautiously."
                if judge_failed else ".")
    st.info(verdict)

    # Judge-reliability banner (PRD §4) above everything else on failure.
    if judge_failed:
        st.error(
            f"⚠️ **Judge failed its reliability check.** The judge agrees with human "
            f"labels less than a second human would be expected to "
            f"(Cohen's Kappa = {agreement.kappa:.3f}, z = {agreement.z_score:+.2f} "
            f"vs the {agreement.baseline_kappa:.2f} baseline, n = {agreement.n}). "
            f"Treat the win probability below with caution."
        )

    col1, col2, col3 = st.columns(3)
    col1.metric("Final P(A beats B)", f"{report.final_prob_a_beats_b:.4f}")
    col2.metric("Winner (leader)", f"{report.leader} — {winner_name}")
    col3.metric("Expected loss (picking leader)", f"{report.final_expected_loss_leader:.4f}")

    st.subheader("Posterior trajectory")
    stop_mode = st.radio(
        "Stopping rule shown on chart",
        ["expected-loss", "probability-threshold"],
        horizontal=True,
        key=f"{key_prefix}_stop_mode",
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
    st.plotly_chart(
        trajectory_figure(report.trajectory, report.config_a_name, stop_n, stop_mode),
        width="stretch",
        key=f"{key_prefix}_trajectory",
    )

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
    if lb.controlled_coefficient is not None:
        rows.append(("Controlled length coefficient", f"{lb.controlled_coefficient:+.3f}"))
    st.table(pd.DataFrame(rows, columns=["Check", "Value"]))
    if lb.controlled_note:
        st.caption(f"Length-control note: {lb.controlled_note}")


def parse_queries(uploaded) -> list[str]:
    """Accept a JSON array of strings or JSONL (one JSON string per line)."""
    raw = uploaded.read().decode("utf-8")
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [str(q) for q in data]
    except json.JSONDecodeError:
        pass
    return [json.loads(line) if line.strip().startswith('"') else line.strip()
            for line in raw.splitlines() if line.strip()]


def build_run_clients():
    """Pick LLM clients for a dashboard-initiated run.

    BAYENGINE_FAKE_LLM=1 selects the offline fakes (integration tests).
    Otherwise clients come from .env keys, exactly like run_eval.py.
    """
    if os.environ.get("BAYENGINE_FAKE_LLM") == "1":
        return (FakeTargetClient(), FAKE_TARGET_MODEL,
                FakeJudgeClient(), FAKE_JUDGE_MODEL)
    load_dotenv()
    judge_client = OpenAICompatClient.from_env()
    if not os.environ.get("ANTHROPIC_API_KEY") or judge_client is None:
        return None
    judge_model = os.environ.get("BAYENGINE_JUDGE_MODEL", "gemma-4-26b-a4b-it")
    return AnthropicClient(), "claude-haiku-4-5", judge_client, judge_model


st.title("bayengine — evaluation dashboard")

tab_view, tab_run = st.tabs(["Saved run", "New evaluation"])

with tab_view:
    if not Path(EVAL_JSON).exists():
        st.error(f"`{EVAL_JSON}` not found — run `python run_eval.py` first, "
                 "or use the **New evaluation** tab.")
    else:
        saved_report = _report_from_json(EVAL_JSON)
        saved_agreement = infer_agreement(saved_report)
        render_report_view(saved_report, saved_agreement, key_prefix="view")
        if Path(FINAL_REPORT_MD).exists():
            with st.expander("Full markdown report"):
                st.markdown(Path(FINAL_REPORT_MD).read_text(encoding="utf-8"))

with tab_run:
    st.caption("Compare two system prompts on the target model, live.")
    prompt_a_text = st.text_area("Prompt A (system prompt)", value=DEFAULT_PROMPT_A,
                                 key="run_prompt_a")
    prompt_b_text = st.text_area("Prompt B (system prompt)", value=DEFAULT_PROMPT_B,
                                 key="run_prompt_b")
    uploaded = st.file_uploader(
        "Queries file — JSON array of strings, or JSONL (optional; a built-in "
        "sample set is used if omitted)",
        type=["json", "jsonl"],
        key="run_queries_file",
    )
    queries = parse_queries(uploaded) if uploaded is not None else DEFAULT_QUERIES
    st.caption(f"{len(queries)} queries loaded"
               + ("" if uploaded is not None else " (built-in sample set)"))

    if st.button("Run Evaluation", type="primary", key="run_button"):
        clients = build_run_clients()
        if clients is None:
            st.error("No API credentials found — put ANTHROPIC_API_KEY and a judge "
                     "key (GEMINI_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY) "
                     "in `.env`, or set BAYENGINE_FAKE_LLM=1 for the offline demo.")
        else:
            target_client, target_model, judge_client, judge_model = clients
            harness = TestHarness(target_client, target_model, max_tokens=768)
            judge = PairwiseJudge(judge_client, judge_model, target_model)
            engine = BetaBinomialEngine()

            progress_slot = st.empty()
            chart_slot = st.empty()

            def on_judgment(i, judgment, point):
                # Live query counter + incremental trajectory redraw.
                status = (f"query {i}/{len(queries)} — "
                          + (f"winner {judgment.winner}" if judgment.winner
                             else "position-swap disagreement (excluded)"))
                progress_slot.text(status)
                if engine.trajectory:
                    chart_slot.plotly_chart(
                        trajectory_figure(engine.trajectory, "prompt A",
                                          stop_n=None, stop_mode="expected-loss"),
                        width="stretch",
                        key=f"live_chart_{i}",
                    )

            evaluation = SequentialEvaluation(
                harness, judge, engine,
                stop_mode=StopMode.EXPECTED_LOSS, loss_threshold=LOSS_THRESHOLD,
                prob_threshold=PROB_THRESHOLD, min_trials=MIN_TRIALS,
                verbose=False, on_judgment=on_judgment,
            )
            with st.spinner("Running evaluation — generating and judging responses..."):
                fresh = evaluation.run(
                    queries,
                    PromptConfig("prompt A", prompt_a_text),
                    PromptConfig("prompt B", prompt_b_text),
                )
            progress_slot.empty()
            chart_slot.empty()
            st.session_state["fresh_report"] = fresh

    if "fresh_report" in st.session_state:
        st.success("Evaluation complete.")
        # Fresh runs have no human labels, so no agreement verdict — the
        # report view handles agreement=None by omitting the banner.
        render_report_view(st.session_state["fresh_report"], None, key_prefix="run")
