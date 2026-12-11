"""Sequential evaluation runner: harness -> judge -> Bayesian engine.

Wires the three components end-to-end. For each query: generate the paired
responses, judge them (position-swap corrected), and — if the two judge
votes agree — feed the Bernoulli outcome into the Beta-Binomial engine.
After every update the stopping rule is checked; the loop exits early once
confidence is sufficient, which is the whole point of sequential testing.

Disagreeing (order-inconsistent) judgments are excluded from the posterior
update but counted, so the report can show the disagreement rate.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from scipy import optimize

from bayengine.anytime import AnytimeDecision, AnytimeEngine, AnytimeTrajectoryPoint
from bayengine.bayes import BetaBinomialEngine, StopDecision, StopMode, TrajectoryPoint
from bayengine.harness import PromptConfig, TestHarness
from bayengine.judge import PairJudgment, PairwiseJudge


def logistic_length_coefficient(x: "np.ndarray", y: "np.ndarray", ridge: float = 0.01):
    """Fit y ~ sigmoid(b0 + b1*x) by ridge-penalized maximum likelihood and
    return b1 — the controlled length-bias coefficient.

    x is the difference in *standardized* lengths (each response's length
    z-scored against its own arm's verbosity baseline), y is 1 when A won.
    A positive b1 means longer-than-usual-for-its-arm responses win more
    often even after controlling for each arm's typical verbosity — an association with relative length. This does not establish causal
    verbosity bias or adjust the posterior. The small ridge penalty
    keeps the estimate finite under perfect separation (e.g. the longer
    response won every single time).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def nll(params):
        b0, b1 = params
        z = b0 + b1 * x
        # log(1+exp(z)) computed stably
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + ridge * (b0**2 + b1**2))

    result = optimize.minimize(nll, x0=[0.0, 0.0], method="BFGS")
    return float(result.x[1])


@dataclass
class LengthBiasSummary:
    """Cheap length-controlled analyses (PRD §2, verbosity bias).

    * longer_win_rate: among decisive judgments with unequal lengths, the
      fraction won by the longer response. ~0.5 means length isn't driving
      the outcome; near 1.0 is a red flag.
    * parity buckets: judgments split at the median |len_a - len_b|; if A's
      win rate differs wildly between "similar-length" and "very-different-
      length" buckets, the winner may be winning on verbosity.
    """

    n_decisive: int = 0
    longer_win_rate: float | None = None
    similar_length_a_win_rate: float | None = None
    different_length_a_win_rate: float | None = None
    mean_len_a: float | None = None
    mean_len_b: float | None = None
    # Controlled analysis (PRD v2 §1): logistic coefficient of the verdict
    # on the difference in per-arm-standardized lengths. None when the data
    # can't support a fit (too few trials, no outcome variation, or an arm
    # with zero length variance); controlled_note says why.
    controlled_coefficient: float | None = None
    controlled_note: str | None = None

    @classmethod
    def from_judgments(cls, judgments: list[PairJudgment]) -> "LengthBiasSummary":
        decisive = [j for j in judgments if j.winner is not None]
        if not decisive:
            return cls()
        summary = cls(
            n_decisive=len(decisive),
            mean_len_a=statistics.fmean(j.len_a for j in decisive),
            mean_len_b=statistics.fmean(j.len_b for j in decisive),
        )
        summary._fit_controlled(decisive)
        unequal = [j for j in decisive if j.len_a != j.len_b]
        if unequal:
            longer_wins = sum(
                1 for j in unequal
                if (j.winner == "A") == (j.len_a > j.len_b)
            )
            summary.longer_win_rate = longer_wins / len(unequal)
        # Bucket by length parity: split at the median |len diff|.
        diffs = sorted(abs(j.len_a - j.len_b) for j in decisive)
        median_diff = diffs[len(diffs) // 2]
        similar = [j for j in decisive if abs(j.len_a - j.len_b) <= median_diff]
        different = [j for j in decisive if abs(j.len_a - j.len_b) > median_diff]
        if similar:
            summary.similar_length_a_win_rate = sum(j.winner == "A" for j in similar) / len(similar)
        if different:
            summary.different_length_a_win_rate = sum(j.winner == "A" for j in different) / len(different)
        return summary

    def _fit_controlled(self, decisive: list[PairJudgment]) -> None:
        """Verbosity-controlled verdict-vs-length analysis.

        Each response's length is z-scored against its own arm's baseline
        (mean/std over the run), so systematic per-arm verbosity — the core
        model-vs-model confound — is removed before asking whether length
        still predicts the verdict.
        """
        if len(decisive) < 4:
            self.controlled_note = "too few decisive judgments for a controlled fit"
            return
        wins = np.array([1.0 if j.winner == "A" else 0.0 for j in decisive])
        if wins.min() == wins.max():
            self.controlled_note = ("one arm won every decisive judgment — verdict has "
                                    "no variation to regress on")
            return
        lens_a = np.array([j.len_a for j in decisive], dtype=float)
        lens_b = np.array([j.len_b for j in decisive], dtype=float)
        std_a, std_b = lens_a.std(), lens_b.std()
        if std_a == 0 or std_b == 0:
            self.controlled_note = "an arm produced constant-length responses"
            return
        z_diff = (lens_a - lens_a.mean()) / std_a - (lens_b - lens_b.mean()) / std_b
        self.controlled_coefficient = logistic_length_coefficient(z_diff, wins)
        self.controlled_note = (
            "positive: longer-than-usual-for-its-arm responses win more often even "
            "after controlling for each arm's typical verbosity; near zero: no detected linear association with relative length. "
            "This diagnostic does not identify or remove causal verbosity bias"
        )


@dataclass
class EvalReport:
    """Everything the CLI prints and a write-up would need."""

    config_a_name: str
    config_b_name: str
    target_model: str
    judge_model: str
    n_queries_judged: int
    n_consistent: int
    n_disagreements: int
    stopped_early: bool
    stop_at_n: int | None            # trial count at which stopping triggered
    stop_decision: StopDecision      # decision under the primary (configured) mode
    alt_stop_decision: StopDecision  # same posterior under the other mode, for comparison
    final_prob_a_beats_b: float
    final_expected_loss_leader: float
    leader: str
    length_bias: LengthBiasSummary
    judgments: list[PairJudgment] = field(default_factory=list)
    trajectory: list[TrajectoryPoint] = field(default_factory=list)
    # Anytime-valid method run on the same judgment stream (PRD v2 §2);
    # None when no AnytimeEngine was attached to the run.
    anytime: AnytimeDecision | None = None
    anytime_trajectory: list[AnytimeTrajectoryPoint] = field(default_factory=list)

    @property
    def disagreement_rate(self) -> float:
        if self.n_queries_judged == 0:
            return 0.0
        return self.n_disagreements / self.n_queries_judged

    def winner_agreement(self) -> str:
        """Explicit statement of whether the two methods agree on the winner."""
        if self.anytime is None:
            return "Anytime-valid method not run."
        bayes_declared = self.stop_at_n is not None
        anytime_declared = self.anytime.rejected_at is not None
        bayes_name = self.config_a_name if self.leader == "A" else self.config_b_name
        anytime_name = (self.config_a_name if self.anytime.leader == "A"
                        else self.config_b_name)
        if bayes_declared and anytime_declared:
            if self.leader == self.anytime.leader:
                return (f"Methods AGREE on the winner: both declare "
                        f"{self.leader} ({bayes_name}).")
            return (f"Methods DISAGREE: Bayesian declares {self.leader} "
                    f"({bayes_name}), anytime-valid declares "
                    f"{self.anytime.leader} ({anytime_name}).")
        if bayes_declared:
            return (f"Bayesian rule declares {self.leader} ({bayes_name}); "
                    f"the anytime-valid rule has NOT rejected the null — no "
                    f"winner under the stricter time-uniform guarantee yet.")
        if anytime_declared:
            return (f"Anytime-valid rule declares {self.anytime.leader} "
                    f"({anytime_name}); the Bayesian rule's threshold was "
                    f"never crossed.")
        return "Neither method reached a decision on this run."

    def render(self) -> str:
        lines = [
            "=" * 62,
            "bayengine — sequential evaluation report",
            "=" * 62,
            f"Target model:        {self.target_model}",
            f"Judge model:         {self.judge_model}",
            f"Config A:            {self.config_a_name}",
            f"Config B:            {self.config_b_name}",
            "-" * 62,
            f"Queries judged:      {self.n_queries_judged}",
            f"Consistent verdicts: {self.n_consistent}",
            f"Position-swap disagreement rate: {self.disagreement_rate:.1%} "
            f"({self.n_disagreements}/{self.n_queries_judged})",
            "-" * 62,
            f"Leader:              {self.leader} "
            f"({self.config_a_name if self.leader == 'A' else self.config_b_name})",
            f"P(A beats B):        {self.final_prob_a_beats_b:.4f}",
            f"Expected loss of picking leader now: {self.final_expected_loss_leader:.4f}",
        ]
        if self.stopped_early:
            lines.append(
                f"Stopping rule [{self.stop_decision.mode.value}] triggered at "
                f"trial n={self.stop_at_n} "
                f"(metric={self.stop_decision.metric:.4f} vs threshold={self.stop_decision.threshold})"
            )
        elif self.stop_at_n is not None:
            lines.append(
                f"Stopping rule [{self.stop_decision.mode.value}] first fired at "
                f"trial n={self.stop_at_n} — early stop disabled, ran all queries "
                f"(final metric={self.stop_decision.metric:.4f} vs threshold={self.stop_decision.threshold})"
            )
        else:
            lines.append(
                f"Stopping rule [{self.stop_decision.mode.value}] did NOT trigger "
                f"(metric={self.stop_decision.metric:.4f} vs threshold={self.stop_decision.threshold}) "
                "— ran out of queries."
            )
        lines.append(
            f"Alt rule [{self.alt_stop_decision.mode.value}]: "
            f"{'would stop' if self.alt_stop_decision.should_stop else 'would NOT stop'} "
            f"(metric={self.alt_stop_decision.metric:.4f} vs threshold={self.alt_stop_decision.threshold})"
        )
        if self.anytime is not None:
            at = self.anytime
            lines.append("-" * 62)
            lines.append("Method comparison (same judgment stream):")
            lines.append(
                f"  bayesian [{self.stop_decision.mode.value} < {self.stop_decision.threshold}]: "
                f"{'stop at n=' + str(self.stop_at_n) if self.stop_at_n is not None else 'no stop'}"
                f"  P(A>B)={self.final_prob_a_beats_b:.4f}  "
                f"E[loss|{self.leader}]={self.final_expected_loss_leader:.4f}"
            )
            lines.append(
                f"  anytime  [e-process, alpha={at.alpha}]: "
                f"{'reject at n=' + str(at.rejected_at) if at.rejected_at is not None else 'no rejection'}"
                f"  e-value={at.e_value:.2f} (threshold {at.threshold:.0f})  "
                f"{100 * (1 - at.alpha):.0f}% CS for P(A wins)=[{at.cs_low:.3f},{at.cs_high:.3f}]"
            )
            lines.append(f"  {self.winner_agreement()}")
        lines.append("-" * 62)
        lb = self.length_bias
        lines.append("Length-bias summary (verbosity check):")
        if lb.n_decisive == 0:
            lines.append("  no decisive judgments — nothing to analyze")
        else:
            lines.append(f"  mean length A: {lb.mean_len_a:.0f} chars | mean length B: {lb.mean_len_b:.0f} chars")
            if lb.longer_win_rate is not None:
                lines.append(f"  longer response won {lb.longer_win_rate:.1%} of decisive comparisons")
            if lb.similar_length_a_win_rate is not None:
                lines.append(f"  A win-rate when lengths similar:   {lb.similar_length_a_win_rate:.1%}")
            if lb.different_length_a_win_rate is not None:
                lines.append(f"  A win-rate when lengths differ:    {lb.different_length_a_win_rate:.1%}")
            if lb.controlled_coefficient is not None:
                lines.append(f"  controlled length coefficient (per-arm standardized): "
                             f"{lb.controlled_coefficient:+.3f}")
            if lb.controlled_note:
                lines.append(f"  ({lb.controlled_note})")
        lines.append("-" * 62)
        lines.append("Posterior trajectory (mean_a [95% CI] | P(A>B) | E[loss] of leader):")
        for p in self.trajectory:
            loss_leader = p.expected_loss_a if p.leader == "A" else p.expected_loss_b
            lines.append(
                f"  n={p.n:>3}  A:{p.wins_a} B:{p.wins_b}  "
                f"mean={p.mean_a:.3f} [{p.ci95_a[0]:.3f},{p.ci95_a[1]:.3f}]  "
                f"P(A>B)={p.prob_a_beats_b:.3f}  "
                f"E[loss|{p.leader}]={loss_leader:.4f}"
            )
        lines.append("=" * 62)
        return "\n".join(lines)


class SequentialEvaluation:
    """Orchestrates the full evaluation loop with early stopping."""

    def __init__(
        self,
        harness: TestHarness,
        judge: PairwiseJudge,
        engine: BetaBinomialEngine,
        stop_mode: StopMode = StopMode.EXPECTED_LOSS,
        loss_threshold: float = 0.01,
        prob_threshold: float = 0.95,
        min_trials: int = 3,
        early_stop: bool = True,
        verbose: bool = True,
        on_judgment=None,
        anytime_engine: "AnytimeEngine | None" = None,
    ):
        self.harness = harness
        self.judge = judge
        self.engine = engine
        self.stop_mode = stop_mode
        self.loss_threshold = loss_threshold
        self.prob_threshold = prob_threshold
        self.min_trials = min_trials
        # early_stop=False judges the whole query set anyway — used when a
        # full validation subset is needed for human-agreement checking.
        self.early_stop = early_stop
        self.verbose = verbose
        # Optional progress hook, called after every judgment as
        # on_judgment(query_index, judgment, trajectory_point) — point is
        # None for flagged (order-inconsistent) judgments that don't update
        # the posterior. Lets a UI show live progress without the runner
        # knowing anything about the UI.
        self.on_judgment = on_judgment
        # Optional anytime-valid engine fed from the SAME judgment stream —
        # the judge is called once per query and both methods consume the
        # identical Bernoulli sequence (PRD v2 §2). The Bayesian engine's
        # stopping rule still governs early stopping; the anytime engine
        # is along for the ride so the report can compare the two.
        self.anytime_engine = anytime_engine

    def _check(self, mode: StopMode) -> StopDecision:
        return self.engine.check_stop(
            mode=mode,
            loss_threshold=self.loss_threshold,
            prob_threshold=self.prob_threshold,
        )

    def run(
        self, queries: Iterable[str], config_a: PromptConfig, config_b: PromptConfig
    ) -> EvalReport:
        judgments: list[PairJudgment] = []
        stopped_early = False
        stop_at_n: int | None = None

        pairs = self.harness.iter_pairs(queries, config_a, config_b)
        i = 0
        while True:
            i += 1
            try:
                pair = next(pairs)
                judgment = self.judge.judge_pair(pair.query, pair.response_a, pair.response_b)
            except StopIteration:
                break
            except Exception as exc:  # noqa: BLE001 — API/network failure mid-run
                # Harness or judge died mid-run. Don't lose the evidence
                # already collected (each judged pair cost real API calls) —
                # finish with what we have.
                if self.verbose:
                    print(f"[{i}] pipeline failed ({exc!r}) — aborting collection, "
                          f"reporting on the {len(judgments)} judgments gathered so far")
                break
            judgments.append(judgment)

            if judgment.winner is None:
                if self.verbose:
                    print(f"[{i}] position-swap disagreement — excluded from posterior "
                          f"(votes: {judgment.vote_original}/{judgment.vote_swapped})")
                if self.on_judgment:
                    self.on_judgment(i, judgment, None)
                continue

            point = self.engine.update(judgment.winner == "A")
            if self.anytime_engine is not None:
                self.anytime_engine.update(judgment.winner == "A")
            if self.on_judgment:
                self.on_judgment(i, judgment, point)
            loss_leader = point.expected_loss_a if point.leader == "A" else point.expected_loss_b
            if self.verbose:
                print(f"[{i}] winner={judgment.winner}  n={point.n}  "
                      f"P(A>B)={point.prob_a_beats_b:.3f}  E[loss|{point.leader}]={loss_leader:.4f}")

            if self.engine.n >= self.min_trials:
                decision = self._check(self.stop_mode)
                if decision.should_stop:
                    if stop_at_n is None:
                        stop_at_n = self.engine.n  # first trial the rule fired
                    if self.early_stop:
                        stopped_early = True
                        if self.verbose:
                            print(f"[{i}] stopping rule triggered at n={stop_at_n} — halting early")
                        break

        primary = self._check(self.stop_mode)
        alt_mode = (
            StopMode.PROBABILITY if self.stop_mode is StopMode.EXPECTED_LOSS
            else StopMode.EXPECTED_LOSS
        )
        alternate = self._check(alt_mode)
        leader = self.engine.leader

        anytime_decision = None
        anytime_trajectory: list[AnytimeTrajectoryPoint] = []
        if self.anytime_engine is not None and self.anytime_engine.n > 0:
            anytime_decision = self.anytime_engine.check_stop()
            anytime_trajectory = list(self.anytime_engine.trajectory)

        return EvalReport(
            config_a_name=config_a.name,
            config_b_name=config_b.name,
            target_model=self.harness.target_model,
            judge_model=self.judge.judge_model,
            n_queries_judged=len(judgments),
            n_consistent=sum(1 for j in judgments if j.consistent),
            n_disagreements=sum(1 for j in judgments if not j.consistent),
            stopped_early=stopped_early,
            stop_at_n=stop_at_n,
            stop_decision=primary,
            alt_stop_decision=alternate,
            final_prob_a_beats_b=self.engine.prob_a_beats_b(),
            final_expected_loss_leader=self.engine.expected_loss(leader),
            leader=leader,
            length_bias=LengthBiasSummary.from_judgments(judgments),
            judgments=judgments,
            trajectory=list(self.engine.trajectory),
            anytime=anytime_decision,
            anytime_trajectory=anytime_trajectory,
        )
