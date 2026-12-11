"""Anytime-valid sequential testing via a Beta(1,1)-mixture e-process.

The competing statistical method to the Bayesian expected-loss engine
(PRD v2 §2). Same Bernoulli data ("did A beat B?"), different inferential
contract: the guarantees here are time-uniform, so the test may be checked
after every single trial and stopped the moment it crosses its threshold
without inflating the type-I error — the property the Bayesian rule lacks.

Construction (checked against the mixture-martingale formulation in Robbins
/ Howard et al. "Time-uniform, nonparametric, nonasymptotic confidence
sequences" and the betting interpretation in Waudby-Smith & Ramdas
"Estimating means of bounded random variables by betting"; the Beta-mixture
is the classic conjugate instance of both):

  * E-process against H0: p = 1/2. After n trials with k wins for A, the
    Beta(1,1)-mixture martingale is

        M_n = Integral_0^1 p^k (1-p)^(n-k) dp / (1/2)^n
            = B(k+1, n-k+1) * 2^n,

    i.e. the Bayes factor against p = 1/2 under a uniform prior on the
    alternative. Under H0 it is a nonnegative martingale with M_0 = 1, so
    Ville's inequality gives P(sup_n M_n >= 1/alpha) <= alpha: rejecting
    the first time M_n >= 1/alpha is anytime-valid at level alpha.

  * Time-uniform confidence sequence for p, from the same mixture applied
    to every null p0 (Robbins' construction):

        M_n(p0) = B(k+1, n-k+1) / (p0^k (1-p0)^(n-k)),
        CS_n = { p0 : M_n(p0) < 1/alpha }
             = { p0 : k ln p0 + (n-k) ln(1-p0) > ln(alpha) + ln B(k+1, n-k+1) }.

    The left side is unimodal in p0 (max at k/n), so CS_n is an interval,
    found by bisection in log space; P(for all n: p in CS_n) >= 1 - alpha.
    We also track the running intersection of the CS over time — valid by
    the same time-uniform guarantee, and monotone for display.

All internal computation is in log space (e-values overflow float64 after
~1000 lopsided trials).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.special import betaln

_LOG_HALF = math.log(0.5)


def log_e_value(wins_a: int, wins_b: int) -> float:
    """ln M_n of the Beta(1,1)-mixture martingale against p = 1/2."""
    n = wins_a + wins_b
    return betaln(wins_a + 1, wins_b + 1) - n * _LOG_HALF


def _confidence_interval(wins_a: int, wins_b: int, alpha: float) -> tuple[float, float]:
    """Instantaneous Robbins-mixture confidence interval for p at level alpha.

    Solves k ln p + (n-k) ln(1-p) = ln(alpha) + ln B(k+1, n-k+1) on each
    side of the mode k/n by bisection. The interval is never empty: the
    log-likelihood at the mode always exceeds the threshold because
    B(k+1, n-k+1) <= max_p p^k (1-p)^(n-k) and ln(alpha) < 0.
    """
    k, n = wins_a, wins_a + wins_b
    if n == 0:
        return (0.0, 1.0)
    threshold = math.log(alpha) + betaln(k + 1, n - k + 1)

    def log_lik(p: float) -> float:
        if k > 0 and p <= 0.0:
            return -math.inf
        if k < n and p >= 1.0:
            return -math.inf
        return (k * math.log(p) if k else 0.0) + ((n - k) * math.log(1 - p) if n - k else 0.0)

    mode = min(max(k / n, 1e-12), 1 - 1e-12)

    def bisect(lo: float, hi: float, increasing: bool) -> float:
        # Find p where log_lik crosses `threshold` on a monotone stretch.
        for _ in range(60):
            mid = (lo + hi) / 2
            above = log_lik(mid) > threshold
            if above == increasing:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    lower = 0.0 if log_lik(0.0) > threshold else bisect(0.0, mode, increasing=True)
    upper = 1.0 if log_lik(1.0) > threshold else bisect(mode, 1.0, increasing=False)
    return (lower, upper)


@dataclass(frozen=True)
class AnytimeTrajectoryPoint:
    """Per-trial state of the e-process and confidence sequence."""

    n: int
    wins_a: int
    wins_b: int
    log_e: float                 # ln M_n
    e_value: float               # M_n (capped to avoid float overflow)
    cs_low: float                # running-intersection CS bounds on p
    cs_high: float
    leader: str                  # 'A' or 'B' (ties break to 'A')
    rejected: bool               # has M crossed 1/alpha at or before this n


@dataclass(frozen=True)
class AnytimeDecision:
    should_stop: bool
    leader: str
    e_value: float               # current M_n
    threshold: float             # 1/alpha
    alpha: float
    rejected_at: int | None      # first n where M_n >= 1/alpha
    cs_low: float
    cs_high: float
    n: int


class AnytimeEngine:
    """Anytime-valid counterpart to BetaBinomialEngine — same incremental
    interface (update / check_stop / trajectory), different guarantee."""

    def __init__(self, alpha: float = 0.05, track_cs: bool = True):
        self.alpha = alpha
        # track_cs=False skips the per-update bisection — used by large
        # simulation studies that only need the rejection decision.
        self.track_cs = track_cs
        self.wins_a = 0
        self.wins_b = 0
        self.rejected_at: int | None = None
        self._cs_low, self._cs_high = 0.0, 1.0
        self.trajectory: list[AnytimeTrajectoryPoint] = []

    @property
    def n(self) -> int:
        return self.wins_a + self.wins_b

    @property
    def leader(self) -> str:
        return "A" if self.wins_a >= self.wins_b else "B"

    def log_e(self) -> float:
        return log_e_value(self.wins_a, self.wins_b)

    def e_value(self) -> float:
        return math.exp(min(self.log_e(), 700.0))

    def update(self, a_won: bool) -> AnytimeTrajectoryPoint:
        if a_won:
            self.wins_a += 1
        else:
            self.wins_b += 1

        log_e = self.log_e()
        # Anytime validity means the FIRST threshold crossing is decisive;
        # the rejection state is sticky by construction (Ville's inequality
        # bounds the supremum of the whole path).
        if self.rejected_at is None and log_e >= math.log(1.0 / self.alpha):
            self.rejected_at = self.n

        if self.track_cs:
            low, high = _confidence_interval(self.wins_a, self.wins_b, self.alpha)
            self._cs_low = max(self._cs_low, low)
            self._cs_high = min(self._cs_high, high)

        point = AnytimeTrajectoryPoint(
            n=self.n, wins_a=self.wins_a, wins_b=self.wins_b,
            log_e=log_e, e_value=math.exp(min(log_e, 700.0)),
            cs_low=self._cs_low, cs_high=self._cs_high,
            leader=self.leader, rejected=self.rejected_at is not None,
        )
        self.trajectory.append(point)
        return point

    def check_stop(self, alpha: float | None = None) -> AnytimeDecision:
        """Stopping decision at the engine's (or an override) level.

        Note: overriding alpha replays crossings and confidence bounds at that
        level, without inheriting a rejection from a looser threshold.
        """
        alpha = alpha if alpha is not None else self.alpha
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between zero and one")
        crossed_at = next((p.n for p in self.trajectory if p.log_e >= math.log(1.0 / alpha)), None)
        low, high = self._cs_low, self._cs_high
        if alpha != self.alpha:
            intervals = [_confidence_interval(p.wins_a, p.wins_b, alpha) for p in self.trajectory]
            low = max((v[0] for v in intervals), default=0.)
            high = min((v[1] for v in intervals), default=1.)
        return AnytimeDecision(
            should_stop=crossed_at is not None,
            leader=self.leader,
            e_value=self.e_value(),
            threshold=1.0 / alpha,
            alpha=alpha,
            rejected_at=crossed_at,
            cs_low=low,
            cs_high=high,
            n=self.n,
        )


def stopping_points_anytime(
    trajectory: list[AnytimeTrajectoryPoint],
    alphas=(0.05, 0.01, 0.001),
) -> list[tuple[float, int | None]]:
    """Threshold-vs-sample-size sweep for the e-process — the anytime
    counterpart of bayes.stopping_points(). For each alpha, the first trial
    where the e-process reached 1/alpha; None if it never did. Reuses the
    already-logged trajectory; no data is re-processed."""
    results: list[tuple[float, int | None]] = []
    for alpha in sorted(alphas, reverse=True):  # loosest (largest alpha) first
        needed = None
        bar = math.log(1.0 / alpha)
        for point in trajectory:
            if point.log_e >= bar:
                needed = point.n
                break
        results.append((alpha, needed))
    return results
