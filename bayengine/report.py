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
    plot_file = plot_trajectory(report, plot_path)
    lb = report.length_bias

    lines = [
        "# bayengine evaluation report",
        "",
    ]
    # Judge reliability is a gate on everything below it: if the judge failed
    # its own human-agreement check, the win probability inherits that doubt —
    # so the warning goes at the top, above the result, not buried in a table.
    if agreement is not None and agreement.band == "below expected agreement":
        lines += [
            "## ⚠️ WARNING — judge failed its reliability check",
            "",
            f"> **The LLM judge (`{report.judge_model}`) agrees with human labels "
            f"less than a second human would be expected to** "
            f"(Cohen's Kappa = {agreement.kappa:.3f}, z = {agreement.z_score:+.2f} "
            f"against the {agreement.baseline_kappa:.2f} human-human baseline, "
            f"n = {agreement.n}). **Treat the win probability below with caution** — "
            "it measures this judge's preferences, which this check indicates may "
            "not track human judgment for this task.",
            "",
        ]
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
        f"| Expected loss at stop (picking leader) | {report.final_expected_loss_leader:.4f} |",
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
        f"| Position-bias disagreement rate | {report.disagreement_rate:.1%} "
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
            "> The Bayesian rule optimizes for fewer queries; the e-process's "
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
            f"| Judge-human Cohen's Kappa | {agreement.kappa:.3f} |",
            f"| Assumed human-human baseline | {agreement.baseline_kappa:.2f} |",
            f"| Standard error (approx.) | {agreement.standard_error:.3f} |",
            f"| z-score | {agreement.z_score:+.2f} |",
            f"| Verdict | **{agreement.band}** |",
            "",
            f"> {agreement.note}",
        ]

    lines += [
        "",
        "## Posterior trajectory",
        "",
        f"![posterior trajectory]({Path(plot_file).name})",
        "",
        "Mean win rate of A with 95% credible interval after each consistent "
        "judgment; the interval narrowing toward the stop line is the number "
        "of queries it took to reach confidence.",
        "",
    ]

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _report_from_json(json_path: str, configs_path: str = "configs.json"):
    """Rebuild an EvalReport from a run_eval.py raw JSON dump.

    The dump predates some report fields (config names, thresholds), so this
    fills sensible defaults where the JSON is silent: names come from
    configs.json when the pair can be identified, thresholds fall back to
    the run_eval defaults.
    """
    import json

    from bayengine.bayes import StopDecision, StopMode
    from bayengine.judge import PairJudgment
    from bayengine.bayes import TrajectoryPoint
    from bayengine.runner import LengthBiasSummary

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    judgments = [PairJudgment(**j) for j in data["judgments"]]
    trajectory = [
        TrajectoryPoint(**{**p, "ci95_a": tuple(p["ci95_a"]), "ci95_b": tuple(p["ci95_b"])})
        for p in data["trajectory"]
    ]

    leader = data["leader"]
    loss = data["final_expected_loss_leader"]
    prob_a = data["final_prob_a_beats_b"]
    stop_at_n = data.get("stop_at_n")
    primary = StopDecision(
        should_stop=stop_at_n is not None,
        mode=StopMode.EXPECTED_LOSS, leader=leader, metric=loss,
        threshold=0.05,  # run_eval default; not recorded in older dumps
        n=len(trajectory),
    )
    prob_leader = prob_a if leader == "A" else 1.0 - prob_a
    alternate = StopDecision(
        should_stop=prob_leader > 0.95,
        mode=StopMode.PROBABILITY, leader=leader, metric=prob_leader,
        threshold=0.95, n=len(trajectory),
    )
    return EvalReport(
        config_a_name="A", config_b_name="B",  # refined by caller if pair known
        target_model=data["target_model"],
        judge_model=data["judge_model"],
        n_queries_judged=len(judgments),
        n_consistent=sum(1 for j in judgments if j.consistent),
        n_disagreements=sum(1 for j in judgments if not j.consistent),
        stopped_early=data.get("stopped_early", False),
        stop_at_n=stop_at_n,
        stop_decision=primary,
        alt_stop_decision=alternate,
        final_prob_a_beats_b=prob_a,
        final_expected_loss_leader=loss,
        leader=leader,
        length_bias=LengthBiasSummary.from_judgments(judgments),
        judgments=judgments,
        trajectory=trajectory,
    )


def infer_agreement(
    report: EvalReport,
    human_labels_path: str = "human_labels.json",
    configs_path: str = "configs.json",
) -> AgreementResult | None:
    """Recompute human-agreement validation for a rebuilt report.

    The raw dump doesn't record which prompt pair was run, so the pair is
    identified by which label set overlaps the judged queries; the pair's
    config names are then filled in on the report from configs.json.
    """
    import json

    labels_file = Path(human_labels_path)
    if not labels_file.exists():
        return None
    all_labels = json.loads(labels_file.read_text(encoding="utf-8"))
    judged_queries = {j.query for j in report.judgments}
    best_pair, best_labels = None, {}
    for pair_name, labels in all_labels.items():
        if not isinstance(labels, dict):
            continue  # skip _comment and other metadata keys
        if len(judged_queries & set(labels)) > len(judged_queries & set(best_labels)):
            best_pair, best_labels = pair_name, labels
    judge_labels = [j.winner for j in report.judgments
                    if j.winner is not None and j.query in best_labels]
    human_labels = [best_labels[j.query] for j in report.judgments
                    if j.winner is not None and j.query in best_labels]
    agreement = validate_agreement(judge_labels, human_labels) if judge_labels else None

    if best_pair:
        configs_file = Path(configs_path)
        if configs_file.exists():
            pair = json.loads(configs_file.read_text(encoding="utf-8")).get(best_pair)
            if pair:
                report.config_a_name = pair["a"]["name"]
                report.config_b_name = pair["b"]["name"]
    return agreement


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
