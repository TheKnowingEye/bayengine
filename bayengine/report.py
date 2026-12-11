"""Final report generator: markdown summary + posterior trajectory plot.

Produces the write-up artifacts: a markdown report containing every headline
metric (stop point, win probability, expected loss, bias diagnostics,
human-agreement validation) and a PNG of the posterior mean with its 95%
credible interval narrowing as evidence accumulates — the "how many queries
did it take to reach confidence" picture the PRD calls the headline result.
"""

from __future__ import annotations

from pathlib import Path

from bayengine.runner import EvalReport
from bayengine.validation import AgreementResult, validate_agreement

# Single-series palette: one accessible blue for the posterior mean + band,
# neutral gray for the chance reference line; text in near-black ink.
_LINE = "#3b6bd6"
_BAND = "#3b6bd6"
_REFERENCE = "#8a8f98"
_INK = "#1a1d21"


def plot_trajectory(report: EvalReport, out_path: str) -> str:
    """Save the posterior-trajectory plot (mean + 95% CI vs trial count)."""
    import matplotlib

    matplotlib.use("Agg")  # headless backend; we only save to file
    import matplotlib.pyplot as plt

    trajectory = report.trajectory
    if not trajectory:
        raise ValueError("cannot plot an empty trajectory")

    ns = [p.n for p in trajectory]
    means = [p.mean_a for p in trajectory]
    ci_low = [p.ci95_a[0] for p in trajectory]
    ci_high = [p.ci95_a[1] for p in trajectory]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.fill_between(ns, ci_low, ci_high, color=_BAND, alpha=0.15,
                    linewidth=0, label="95% credible interval")
    ax.plot(ns, means, color=_LINE, linewidth=2, marker="o", markersize=4,
            label=f"posterior mean win rate of A ({report.config_a_name})")
    ax.axhline(0.5, color=_REFERENCE, linewidth=1, linestyle="--")
    ax.annotate("no difference (0.5)", xy=(ns[-1], 0.5),
                xytext=(-4, 5), textcoords="offset points",
                ha="right", fontsize=8, color=_REFERENCE)
    if report.stop_at_n is not None:
        ax.axvline(report.stop_at_n, color=_INK, linewidth=1, linestyle=":")
        label = "stopped" if report.stopped_early else "stop rule fired"
        ax.annotate(f"{label} at n={report.stop_at_n}",
                    xy=(report.stop_at_n, 1.0), xytext=(4, -10),
                    textcoords="offset points", fontsize=8, color=_INK)

    ax.set_xlabel("consistent judgments (Bernoulli trials)", color=_INK)
    ax.set_ylabel(f"P(win) of A vs B", color=_INK)
    ax.set_title(
        f"Posterior trajectory — {report.config_a_name} vs {report.config_b_name}",
        color=_INK, fontsize=11,
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(ns)
    ax.grid(axis="y", color="#e4e6e9", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def write_final_report(
    report: EvalReport,
    agreement: AgreementResult | None,
    out_path: str = "final_report.md",
    plot_path: str = "trajectory.png",
) -> str:
    """Write the markdown report (and its trajectory plot) to disk."""
    plot_file = plot_trajectory(report, plot_path) if report.trajectory else None
    lb = report.length_bias

    lines = [
        "# bayengine evaluation report",
        "",
    ]
    lines += ["> Probabilities describe preferences among retained, order-consistent judgments. "
              "They do not establish human preference or model quality on other tasks.", ""]
    lines += [
        f"**{report.config_a_name}** (A) vs **{report.config_b_name}** (B) "
        f"on `{report.target_model}`, judged by `{report.judge_model}`.",
        "",
        "## Result",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Winner (leader) | {report.leader} "
        f"({report.config_a_name if report.leader == 'A' else report.config_b_name}) |",
        f"| Query count at stop | "
        f"{report.stop_at_n if report.stopped_early else (f'{report.stop_at_n} (rule first fired; early stop disabled, ran {report.n_queries_judged} queries)' if report.stop_at_n is not None else f'never triggered (ran {report.n_queries_judged} queries)')} |",
        f"| Final P(A beats B) | {report.final_prob_a_beats_b:.4f} |",
        f"| Final expected loss (picking leader) | {report.final_expected_loss_leader:.4f} |",
        f"| Stopping rule | {report.stop_decision.mode.value} "
        f"(threshold {report.stop_decision.threshold}) |",
        f"| Alternative rule ({report.alt_stop_decision.mode.value}) | "
        f"{'would stop' if report.alt_stop_decision.should_stop else 'would not stop'} "
        f"(metric {report.alt_stop_decision.metric:.4f}) |",
        "",
        "## Judge bias diagnostics",
        "",
        f"| Check | Value |",
        f"|---|---|",
        f"| Position-swap disagreement rate | {report.disagreement_rate:.1%} "
        f"({report.n_disagreements}/{report.n_queries_judged} judgments flagged and excluded) |",
        f"| Mean response length A / B | "
        f"{lb.mean_len_a:.0f} / {lb.mean_len_b:.0f} chars |" if lb.mean_len_a is not None
        else "| Mean response length A / B | n/a |",
    ]
    if lb.longer_win_rate is not None:
        lines.append(f"| Longer response win rate | {lb.longer_win_rate:.1%} |")
    if lb.similar_length_a_win_rate is not None:
        lines.append(f"| A win rate, similar lengths | {lb.similar_length_a_win_rate:.1%} |")
    if lb.different_length_a_win_rate is not None:
        lines.append(f"| A win rate, different lengths | {lb.different_length_a_win_rate:.1%} |")
    if lb.controlled_coefficient is not None:
        lines.append(f"| Controlled length coefficient (per-arm standardized) | "
                     f"{lb.controlled_coefficient:+.3f} |")
    if lb.controlled_note:
        lines.append("")
        lines.append(f"> Length-control note: {lb.controlled_note}")

    if report.anytime is not None:
        at = report.anytime
        lines += [
            "",
            "## Method comparison — Bayesian vs anytime-valid (same judgments)",
            "",
            "| | Bayesian (expected loss) | Anytime-valid (e-process) |",
            "|---|---|---|",
            f"| Stopping point | "
            f"{'n = ' + str(report.stop_at_n) if report.stop_at_n is not None else 'not reached'} "
            f"(threshold {report.stop_decision.threshold}) | "
            f"{'n = ' + str(at.rejected_at) if at.rejected_at is not None else 'not reached'} "
            f"(α = {at.alpha}) |",
            f"| Final confidence | P(A beats B) = {report.final_prob_a_beats_b:.4f}, "
            f"E[loss\\|{report.leader}] = {report.final_expected_loss_leader:.4f} | "
            f"e-value = {at.e_value:.2f} vs threshold {at.threshold:.0f}, "
            f"{100 * (1 - at.alpha):.0f}% CS for P(A wins) = "
            f"[{at.cs_low:.3f}, {at.cs_high:.3f}] |",
            f"| Winner | {report.leader} | "
            f"{at.leader if at.rejected_at is not None else 'undecided'} |",
            "",
            f"> {report.winner_agreement()}",
            "",
            "> Bayesian stopping uses a user-selected posterior risk threshold; the e-process's "
            "guarantee is time-uniform — its type-I error stays controlled no "
            "matter how often you peek or when you stop.",
        ]

    lines += ["", "## Human-agreement validation (judge reliability)", ""]
    if agreement is None:
        lines.append("_No human labels supplied for this run — validation skipped._")
    else:
        lines += [
            f"| Metric | Value |",
            f"|---|---|",
            f"| Validation items | {agreement.n} |",
            f"| Judge-human Cohen's Kappa | {agreement.kappa_text} |",
            f"| Raw agreement | {agreement.accuracy:.1%} |",
            f"| Raw agreement 95% Wilson interval | {agreement.accuracy_ci95[0]:.1%}–{agreement.accuracy_ci95[1]:.1%} |",
            f"| Interpretation | {agreement.band} |",
            "",
            f"> {agreement.note}",
        ]

    lines += [
        "",
        "## Posterior trajectory",
        "",
        f"![posterior trajectory]({Path(plot_file).name})" if plot_file else "No retained judgments: no posterior trajectory.",
        "",
        "Mean win rate of A with 95% credible interval after each consistent "
        "judgment; the interval narrowing toward the stop line is the number "
        "of queries it took to reach confidence.",
        "",
    ]

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _report_from_json(json_path: str, configs_path: str = "configs.json"):
    """Recompute metrics from archived verdicts, never trust stale posterior fields.

    Historical files without thresholds use documented CLI defaults. This
    replays collected evidence only; it cannot recover queries never collected.
    """
    import json
    from bayengine.anytime import AnytimeEngine
    from bayengine.bayes import BetaBinomialEngine, StopMode
    from bayengine.judge import PairJudgment
    from bayengine.runner import LengthBiasSummary

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    judgments = [PairJudgment(**j) for j in data["judgments"]]
    engine = BetaBinomialEngine()
    anytime = AnytimeEngine(alpha=data.get("anytime", {}).get("alpha", .05) if data.get("anytime") else .05)
    mode = StopMode(data.get("stop_mode", "expected_loss"))
    loss_threshold = data.get("loss_threshold", .05)
    prob_threshold = data.get("prob_threshold", .95)
    min_trials = data.get("min_trials", 3)
    stop_at_n = None
    for j in judgments:
        if j.winner is None:
            continue
        engine.update(j.winner == "A")
        anytime.update(j.winner == "A")
        if engine.n >= min_trials and engine.check_stop(mode, loss_threshold, prob_threshold).should_stop:
            if stop_at_n is None:
                stop_at_n = engine.n
    primary = engine.check_stop(mode, loss_threshold, prob_threshold)
    alternate = engine.check_stop(StopMode.PROBABILITY if mode is StopMode.EXPECTED_LOSS
                                  else StopMode.EXPECTED_LOSS, loss_threshold, prob_threshold)
    return EvalReport(
        config_a_name=data.get("config_a_name", "A"), config_b_name=data.get("config_b_name", "B"),
        target_model=data["target_model"], judge_model=data["judge_model"],
        n_queries_judged=len(judgments), n_consistent=engine.n,
        n_disagreements=len(judgments)-engine.n,
        # Re-analysis did not stop collection. Show hypothetical first crossing.
        stopped_early=False, stop_at_n=stop_at_n,
        stop_decision=primary, alt_stop_decision=alternate,
        final_prob_a_beats_b=engine.prob_a_beats_b(),
        final_expected_loss_leader=engine.expected_loss(engine.leader), leader=engine.leader,
        length_bias=LengthBiasSummary.from_judgments(judgments), judgments=judgments,
        trajectory=engine.trajectory, anytime=anytime.check_stop() if engine.n else None,
        anytime_trajectory=anytime.trajectory,
    )


def infer_agreement(
    report: EvalReport,
    human_labels_path: str = "human_labels.json",
    configs_path: str = "configs.json",
) -> AgreementResult | None:
    """Validate only against labels bound to exact generated responses."""
    import json
    from bayengine.validation import agreement_for_judgments
    path = Path(human_labels_path)
    if not path.exists():
        return None
    return agreement_for_judgments(report.judgments, json.loads(path.read_text(encoding="utf-8")))


def main() -> None:
    """Regenerate final_report.md (+ trajectory plot) from a raw JSON dump:

        python -m bayengine.report [eval_full.json] [--out final_report.md]
    """
    import argparse

    parser = argparse.ArgumentParser(description="regenerate the final report from a raw eval JSON dump")
    parser.add_argument("json_path", nargs="?", default="eval_full.json")
    parser.add_argument("--human-labels", default="human_labels.json")
    parser.add_argument("--configs", default="configs.json")
    parser.add_argument("--out", default="final_report.md")
    args = parser.parse_args()

    report = _report_from_json(args.json_path, args.configs)
    agreement = infer_agreement(report, args.human_labels, args.configs)

    plot_path = str(Path(args.out).with_suffix("")) + "_trajectory.png"
    write_final_report(report, agreement, args.out, plot_path)
    if agreement is not None:
        print(f"agreement: {agreement.render()}")
    print(f"final report written to {args.out} (plot: {plot_path})")


if __name__ == "__main__":
    main()
