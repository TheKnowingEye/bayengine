"""Bayesian sequential testing engine — Beta-Binomial conjugate model.

Each consistent pairwise judgment is a Bernoulli trial ("did A beat B?").
Both arms carry a Beta posterior with a Beta(1, 1) prior; because trials
are paired, A's wins are B's losses, so the posteriors are mirror images —
we still maintain and sample both explicitly, matching the bayesAB-style
Monte Carlo comparison the PRD calls for.

Closed-form conjugacy means no MCMC: posteriors are exact Beta
distributions via scipy.stats.beta.

Stopping rules (PRD §3):
  * EXPECTED_LOSS (primary): stop when the expected loss — in win-rate
    terms — of stopping now and picking the current leader falls below a
    configurable threshold. This is the "Risk" metric from Bayesian A/B
    testing writeups: E[max(p_other - p_leader, 0)].
  * PROBABILITY: the simpler "P(leader beats other) > X" rule, kept so
    reports can compare the two.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy import stats


class StopMode(enum.Enum):
    EXPECTED_LOSS = "expected_loss"
    PROBABILITY = "probability"


@dataclass(frozen=True)
class TrajectoryPoint:
    """Full posterior state after one Bernoulli update (PRD: logged after
    every query so 'queries needed to reach confidence' can be plotted)."""

    n: int                      # trials observed so far
    wins_a: int
    wins_b: int
    mean_a: float               # posterior mean of A's win rate
    mean_b: float
    ci95_a: tuple[float, float]  # 95% credible interval
    ci95_b: tuple[float, float]
    prob_a_beats_b: float
    expected_loss_a: float      # risk of stopping now and picking A
    expected_loss_b: float
    leader: str                 # 'A' or 'B' (ties break to 'A')


@dataclass(frozen=True)
class StopDecision:
    should_stop: bool
    mode: StopMode
    leader: str
    metric: float               # expected loss of leader, or P(leader wins)
    threshold: float
    n: int


DEFAULT_SWEEP_THRESHOLDS = (0.001, 0.005, 0.01, 0.02, 0.05)


def stopping_points(
    trajectory: Sequence[TrajectoryPoint],
    thresholds: Iterable[float] = DEFAULT_SWEEP_THRESHOLDS,
    min_trials: int = 1,
) -> list[tuple[float, int | None]]:
    """Confidence-vs-sample-size analysis over an already-logged trajectory.

    For each expected-loss threshold, find the first trial at which the
    leader's expected loss dropped below it — i.e. where a run with that
    threshold would have stopped. Returns (threshold, queries_needed) pairs,
    strictest first; queries_needed is None when the trajectory never
    reached that confidence.

    This is pure re-analysis of trajectory data already computed during the
    run — no judge calls are re-made. It answers "how many more queries
    would a stricter (or fixed-sample) test have needed?". Stricter
    thresholds always need equal-or-more queries: any trial whose loss is
    under a strict bound is also under every looser one.
    """
    results: list[tuple[float, int | None]] = []
    for threshold in sorted(thresholds):
        needed = None
        for point in trajectory:
            if point.n < min_trials:
                continue
            loss_leader = (
                point.expected_loss_a if point.leader == "A" else point.expected_loss_b
            )
            if loss_leader < threshold:
                needed = point.n
                break
        results.append((threshold, needed))
    return results


class BetaBinomialEngine:
    """Sequential Beta-Binomial engine over paired Bernoulli trials."""

    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        mc_samples: int = 200_000,
        seed: int | None = 42,
    ):
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.mc_samples = mc_samples
        self._rng = np.random.default_rng(seed)
        self.wins_a = 0
        self.wins_b = 0
        self.trajectory: list[TrajectoryPoint] = []

    # --- posterior parameters -------------------------------------------
    @property
    def n(self) -> int:
        return self.wins_a + self.wins_b

    def _posterior_params(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """(alpha, beta) for A's and B's win-rate posteriors."""
        post_a = (self.prior_alpha + self.wins_a, self.prior_beta + self.wins_b)
        post_b = (self.prior_alpha + self.wins_b, self.prior_beta + self.wins_a)
        return post_a, post_b

    def _sample_posteriors(self) -> tuple[np.ndarray, np.ndarray]:
        (a_alpha, a_beta), (b_alpha, b_beta) = self._posterior_params()
        draws_a = stats.beta.rvs(a_alpha, a_beta, size=self.mc_samples, random_state=self._rng)
        draws_b = stats.beta.rvs(b_alpha, b_beta, size=self.mc_samples, random_state=self._rng)
        return draws_a, draws_b

    # --- metrics ---------------------------------------------------------
    def prob_a_beats_b(self) -> float:
        """Monte Carlo P(p_A > p_B): sample both posteriors, compare draws."""
        draws_a, draws_b = self._sample_posteriors()
        return float(np.mean(draws_a > draws_b))

    def expected_loss(self, variant: str) -> float:
        """Expected loss (in win-rate terms) of stopping now and picking
        `variant`: E[max(p_other - p_variant, 0)]."""
        draws_a, draws_b = self._sample_posteriors()
        if variant == "A":
            return float(np.mean(np.maximum(draws_b - draws_a, 0.0)))
        if variant == "B":
            return float(np.mean(np.maximum(draws_a - draws_b, 0.0)))
        raise ValueError(f"variant must be 'A' or 'B', got {variant!r}")

    @property
    def leader(self) -> str:
        return "A" if self.wins_a >= self.wins_b else "B"

    # --- sequential updates ----------------------------------------------
    def update(self, a_won: bool) -> TrajectoryPoint:
        """Record one Bernoulli trial and log the full posterior state."""
        if a_won:
            self.wins_a += 1
        else:
            self.wins_b += 1

        (a_alpha, a_beta), (b_alpha, b_beta) = self._posterior_params()
        draws_a, draws_b = self._sample_posteriors()
        point = TrajectoryPoint(
            n=self.n,
            wins_a=self.wins_a,
            wins_b=self.wins_b,
            mean_a=a_alpha / (a_alpha + a_beta),
            mean_b=b_alpha / (b_alpha + b_beta),
            ci95_a=tuple(stats.beta.ppf([0.025, 0.975], a_alpha, a_beta)),
            ci95_b=tuple(stats.beta.ppf([0.025, 0.975], b_alpha, b_beta)),
            prob_a_beats_b=float(np.mean(draws_a > draws_b)),
            expected_loss_a=float(np.mean(np.maximum(draws_b - draws_a, 0.0))),
            expected_loss_b=float(np.mean(np.maximum(draws_a - draws_b, 0.0))),
            leader=self.leader,
        )
        self.trajectory.append(point)
        return point

    def check_stop(
        self,
        mode: StopMode = StopMode.EXPECTED_LOSS,
        loss_threshold: float = 0.01,
        prob_threshold: float = 0.95,
    ) -> StopDecision:
        """Evaluate the stopping rule against the current posterior."""
        leader = self.leader
        if mode is StopMode.EXPECTED_LOSS:
            metric = self.expected_loss(leader)
            return StopDecision(
                should_stop=metric < loss_threshold,
                mode=mode, leader=leader, metric=metric,
                threshold=loss_threshold, n=self.n,
            )
        prob = self.prob_a_beats_b()
        prob_leader = prob if leader == "A" else 1.0 - prob
        return StopDecision(
            should_stop=prob_leader > prob_threshold,
            mode=mode, leader=leader, metric=prob_leader,
            threshold=prob_threshold, n=self.n,
        )
