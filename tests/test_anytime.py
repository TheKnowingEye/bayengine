"""Tests for the anytime-valid e-process engine (PRD v2 §2).

Includes the two MANDATORY simulation checks the spec calls non-optional:
empirical type-I error at or below alpha under p=0.5, and time-uniform
confidence-sequence coverage at a known p. Both reuse the seeded-simulation
pattern from test_bayes.py.
"""

import math

import numpy as np
import pytest

from bayengine.anytime import (
    AnytimeEngine,
    log_e_value,
    stopping_points_anytime,
)
from bayengine.bayes import BetaBinomialEngine, StopMode
from bayengine.fakes import FakeJudgeClient, FakeTargetClient
from bayengine.harness import PromptConfig, TestHarness
from bayengine.judge import PairwiseJudge
from bayengine.runner import SequentialEvaluation


class TestMartingaleValues:
    """Hand-checked e-values: M_n = B(k+1, n-k+1) * 2^n."""

    def test_known_values(self):
        assert math.exp(log_e_value(0, 0)) == pytest.approx(1.0)      # M_0 = 1
        assert math.exp(log_e_value(1, 0)) == pytest.approx(1.0)      # B(2,1)*2 = 1
        assert math.exp(log_e_value(2, 0)) == pytest.approx(4 / 3)    # B(3,1)*4
        assert math.exp(log_e_value(1, 1)) == pytest.approx(2 / 3)    # B(2,2)*4
        # 10 straight wins: B(11,1)*2^10 = 1024/11
        assert math.exp(log_e_value(10, 0)) == pytest.approx(1024 / 11)

    def test_martingale_property_one_step(self):
        # E[M_{n+1} | M_n] = M_n under p = 1/2, checked at a few states.
        for k, n in [(0, 0), (3, 5), (7, 10)]:
            here = math.exp(log_e_value(k, n - k))
            up = math.exp(log_e_value(k + 1, n - k))
            down = math.exp(log_e_value(k, n - k + 1))
            assert 0.5 * up + 0.5 * down == pytest.approx(here)

    def test_first_rejection_at_alpha_05_needs_8_straight_wins(self):
        # 2^n/(n+1) crosses 20 first at n=8 (256/9 = 28.4; n=7 gives 16).
        engine = AnytimeEngine(alpha=0.05)
        for i in range(1, 9):
            engine.update(True)
            if i < 8:
                assert engine.rejected_at is None, f"rejected too early at n={i}"
        assert engine.rejected_at == 8


class TestAlphaControl:
    """MANDATORY (PRD v2 §2): empirical rejection rate <= alpha under H0."""

    def test_type_one_error_at_most_alpha_under_null(self):
        alpha = 0.05
        replications, horizon = 800, 150
        rng = np.random.default_rng(2026)
        rejections = 0
        for _ in range(replications):
            engine = AnytimeEngine(alpha=alpha, track_cs=False)
            outcomes = rng.random(horizon) < 0.5  # true p = 0.5 (H0)
            for outcome in outcomes:
                engine.update(bool(outcome))
                if engine.rejected_at is not None:
                    rejections += 1
                    break
        empirical = rejections / replications
        # Ville's inequality guarantees the TRUE rate <= alpha uniformly over
        # the whole (infinite) path; at this horizon the mixture's actual
        # rate is well below alpha, so the nominal bound must hold with room
        # to spare even under Monte Carlo noise. If this fails, report the
        # empirical rate — do NOT loosen the tolerance.
        assert empirical <= alpha, (
            f"anytime-valid guarantee violated: empirical rejection rate "
            f"{empirical:.4f} > alpha={alpha} over {replications} replications"
        )

    def test_power_under_clear_alternative(self):
        # p = 0.8: the e-process must reject reasonably fast, or the
        # guarantee is being bought with uselessness.
        rng = np.random.default_rng(7)
        stop_times = []
        for _ in range(100):
            engine = AnytimeEngine(alpha=0.05, track_cs=False)
            for _ in range(300):
                engine.update(bool(rng.random() < 0.8))
                if engine.rejected_at is not None:
                    break
            stop_times.append(engine.rejected_at)
        rejected = [t for t in stop_times if t is not None]
        assert len(rejected) >= 95, f"only {len(rejected)}/100 rejected at p=0.8"
        assert float(np.median(rejected)) < 40


class TestConfidenceSequenceCoverage:
    """MANDATORY (PRD v2 §2): the CS covers the true p time-uniformly."""

    def test_time_uniform_coverage_at_known_p(self):
        alpha = 0.05
        true_p = 0.8
        replications, horizon = 400, 100
        rng = np.random.default_rng(99)
        misses = 0
        for _ in range(replications):
            engine = AnytimeEngine(alpha=alpha)
            covered_everywhere = True
            for _ in range(horizon):
                point = engine.update(bool(rng.random() < true_p))
                if not (point.cs_low <= true_p <= point.cs_high):
                    covered_everywhere = False
                    break
            if not covered_everywhere:
                misses += 1
        miscoverage = misses / replications
        assert miscoverage <= alpha, (
            f"time-uniform coverage violated: true p left the CS in "
            f"{miscoverage:.4f} of replications (alpha={alpha})"
        )

    def test_cs_narrows_and_stays_ordered(self):
        rng = np.random.default_rng(5)
        engine = AnytimeEngine(alpha=0.05)
        widths = []
        for _ in range(80):
            point = engine.update(bool(rng.random() < 0.7))
            assert 0.0 <= point.cs_low <= point.cs_high <= 1.0
            widths.append(point.cs_high - point.cs_low)
        # Running intersection is monotone non-increasing in width.
        assert all(w2 <= w1 + 1e-12 for w1, w2 in zip(widths, widths[1:]))
        assert widths[-1] < 0.5


class TestEngineInterface:
    def test_check_stop_shape(self):
        engine = AnytimeEngine(alpha=0.05)
        for _ in range(10):
            engine.update(True)
        decision = engine.check_stop()
        assert decision.should_stop
        assert decision.leader == "A"
        assert decision.rejected_at == 8
        assert decision.threshold == pytest.approx(20.0)
        assert decision.cs_low > 0.5  # CS excludes the null by rejection time

    def test_stopping_points_sweep_monotone(self):
        engine = AnytimeEngine(alpha=0.001)  # engine alpha irrelevant to sweep
        for _ in range(30):
            engine.update(True)
        sweep = stopping_points_anytime(engine.trajectory, alphas=(0.05, 0.01, 0.001))
        as_num = [float("inf") if n is None else n for _, n in sweep]
        # Loosest alpha first; stricter alphas need equal-or-more trials.
        assert as_num == sorted(as_num)
        assert dict(sweep)[0.05] == 8


class CountingJudgeClient(FakeJudgeClient):
    def __init__(self):
        self.calls = 0

    def complete(self, **kwargs):
        self.calls += 1
        return super().complete(**kwargs)


class TestDualEngineRunner:
    def test_both_engines_fed_from_single_judge_stream(self):
        judge_client = CountingJudgeClient()
        harness = TestHarness(FakeTargetClient(), target_model="claude-haiku-4-5")
        judge = PairwiseJudge(judge_client, "gpt-5.2", "claude-haiku-4-5")
        bayes = BetaBinomialEngine(mc_samples=20_000, seed=1)
        anytime = AnytimeEngine(alpha=0.05)
        evaluation = SequentialEvaluation(
            harness, judge, bayes,
            stop_mode=StopMode.EXPECTED_LOSS, early_stop=False,
            verbose=False, anytime_engine=anytime,
        )
        queries = [f"q{i}" for i in range(10)]
        report = evaluation.run(
            queries,
            PromptConfig("a", "explain your reasoning in detail"),
            PromptConfig("b", "be brief"),
        )
        # Judge called exactly twice per query (position swap) — NOT doubled
        # by the second engine.
        assert judge_client.calls == 2 * len(queries)
        # Both engines saw the identical Bernoulli stream.
        assert anytime.n == bayes.n == report.n_consistent
        assert report.anytime is not None
        assert len(report.anytime_trajectory) == report.n_consistent
        # 10 straight A-wins: both methods declare A and agree.
        assert report.anytime.rejected_at == 8
        assert "AGREE" in report.winner_agreement()
        rendered = report.render()
        assert "Method comparison" in rendered
        assert "anytime" in rendered


def test_stricter_alpha_does_not_inherit_looser_rejection():
    e = AnytimeEngine(alpha=.05)
    for _ in range(8):
        e.update(True)
    assert e.check_stop().should_stop
    strict = e.check_stop(alpha=.001)
    assert not strict.should_stop and strict.rejected_at is None
    assert strict.cs_low < .5 < strict.cs_high
    for _ in range(6):
        e.update(True)
    assert e.check_stop(alpha=.001).should_stop
