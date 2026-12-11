"""Tests for the Beta-Binomial sequential engine (goal criteria a)."""

import json
from pathlib import Path

import numpy as np
import pytest

from bayengine.bayes import (
    BetaBinomialEngine,
    StopMode,
    TrajectoryPoint,
    stopping_points,
)


def make_engine(**kwargs) -> BetaBinomialEngine:
    defaults = dict(mc_samples=100_000, seed=7)
    defaults.update(kwargs)
    return BetaBinomialEngine(**defaults)


class TestPosteriorUpdates:
    """Posterior parameters against known win/loss sequences."""

    def test_prior_is_beta_1_1(self):
        engine = make_engine()
        (a_alpha, a_beta), (b_alpha, b_beta) = engine._posterior_params()
        assert (a_alpha, a_beta) == (1.0, 1.0)
        assert (b_alpha, b_beta) == (1.0, 1.0)

    def test_known_sequence_7_wins_3_losses(self):
        engine = make_engine()
        for outcome in [True] * 7 + [False] * 3:
            engine.update(outcome)
        (a_alpha, a_beta), (b_alpha, b_beta) = engine._posterior_params()
        # Beta(1,1) prior + 7 A-wins, 3 B-wins.
        assert (a_alpha, a_beta) == (8.0, 4.0)
        assert (b_alpha, b_beta) == (4.0, 8.0)
        last = engine.trajectory[-1]
        assert last.n == 10
        assert last.wins_a == 7 and last.wins_b == 3
        assert last.mean_a == pytest.approx(8 / 12)
        assert last.mean_b == pytest.approx(4 / 12)

    def test_trajectory_logged_after_every_update(self):
        engine = make_engine()
        for outcome in [True, False, True, True, False]:
            engine.update(outcome)
        assert len(engine.trajectory) == 5
        assert [p.n for p in engine.trajectory] == [1, 2, 3, 4, 5]
        # CI bounds must bracket the mean and lie in [0, 1].
        for p in engine.trajectory:
            lo, hi = p.ci95_a
            assert 0.0 <= lo < p.mean_a < hi <= 1.0

    def test_prob_a_beats_b_symmetric_when_tied(self):
        engine = make_engine()
        for outcome in [True, False] * 5:
            engine.update(outcome)
        assert engine.prob_a_beats_b() == pytest.approx(0.5, abs=0.02)

    def test_prob_a_beats_b_high_when_lopsided(self):
        engine = make_engine()
        for outcome in [True] * 15 + [False] * 2:
            engine.update(outcome)
        assert engine.prob_a_beats_b() > 0.95

    def test_expected_loss_requires_valid_variant(self):
        engine = make_engine()
        with pytest.raises(ValueError):
            engine.expected_loss("C")


class TestExpectedLossConvergence:
    """Expected loss must shrink as evidence accumulates in a simulation
    with a known true win-rate difference (true P(A wins) = 0.8)."""

    def test_expected_loss_decreases_with_evidence(self):
        rng = np.random.default_rng(123)
        engine = make_engine()
        losses = []
        for _ in range(60):
            point = engine.update(bool(rng.random() < 0.8))
            loss_leader = (
                point.expected_loss_a if point.leader == "A" else point.expected_loss_b
            )
            losses.append(loss_leader)
        early = float(np.mean(losses[:10]))
        late = float(np.mean(losses[-10:]))
        assert late < early, f"expected loss should shrink: early={early}, late={late}"
        # With 60 trials at p=0.8, the leader's risk should be tiny.
        assert late < 0.01


class TestStoppingPointsSweep:
    """Confidence-vs-sample-size analysis over an existing trajectory."""

    @staticmethod
    def load_real_trajectory() -> list[TrajectoryPoint]:
        """Trajectory from the real Gemma-judged run (eval_full.json)."""
        dump = json.loads(
            (Path(__file__).parent.parent / "eval_full.json").read_text(encoding="utf-8")
        )
        return [
            TrajectoryPoint(**{**p, "ci95_a": tuple(p["ci95_a"]), "ci95_b": tuple(p["ci95_b"])})
            for p in dump["trajectory"]
        ]

    def test_stricter_thresholds_need_equal_or_more_queries(self):
        trajectory = self.load_real_trajectory()
        sweep = stopping_points(trajectory)  # strictest first
        assert len(sweep) == 5
        counts = [needed for _, needed in sweep]
        # Compare adjacent pairs, treating None (never reached) as infinity.
        as_number = [float("inf") if c is None else c for c in counts]
        for stricter, looser in zip(as_number, as_number[1:]):
            assert stricter >= looser, (
                f"stricter threshold needed fewer queries than looser one: {sweep}"
            )

    def test_real_trajectory_known_crossings(self):
        # Correct paired posterior regrets, independently checked by quadrature.
        trajectory = self.load_real_trajectory()
        assert trajectory[0].expected_loss_a == pytest.approx(1/12)
        assert trajectory[1].expected_loss_a == pytest.approx(1/32)
        sweep = dict(stopping_points(trajectory))
        assert sweep[0.05] == 2
        assert sweep[0.01] == 11
        assert sweep[0.005] is None
        assert sweep[0.001] is None

    def test_min_trials_respected(self):
        trajectory = self.load_real_trajectory()
        sweep = dict(stopping_points(trajectory, thresholds=[0.05], min_trials=3))
        assert sweep[0.05] == 8

    def test_custom_thresholds_and_synthetic_trajectory(self):
        engine = BetaBinomialEngine(mc_samples=50_000, seed=5)
        for outcome in [True] * 12:
            engine.update(outcome)
        # Threshold 0.0 is unreachable by definition (loss >= 0 always);
        # positive thresholds can be hit once the MC loss estimate hits 0.0.
        sweep = dict(stopping_points(engine.trajectory, thresholds=[0.5, 0.0]))
        assert sweep[0.5] == 1
        assert sweep[0.0] is None


class TestStoppingRule:
    """The stopping rule triggers correctly in the same simulation."""

    def test_expected_loss_stop_triggers_with_clear_winner(self):
        rng = np.random.default_rng(99)
        engine = make_engine()
        stopped_at = None
        for i in range(1, 201):
            engine.update(bool(rng.random() < 0.8))
            decision = engine.check_stop(StopMode.EXPECTED_LOSS, loss_threshold=0.01)
            if decision.should_stop:
                stopped_at = i
                assert decision.leader == "A"
                assert decision.metric < 0.01
                break
        assert stopped_at is not None, "stopping rule never triggered with p=0.8"
        assert stopped_at < 100, f"took implausibly long to stop: {stopped_at}"

    def test_no_early_stop_when_arms_equal(self):
        # Perfectly alternating outcomes: the posterior stays centered and
        # the leader's expected loss stays far above a tight threshold.
        engine = make_engine()
        for outcome in [True, False] * 10:
            engine.update(outcome)
            decision = engine.check_stop(StopMode.EXPECTED_LOSS, loss_threshold=0.01)
            assert not decision.should_stop

    def test_probability_mode_stop(self):
        engine = make_engine()
        for outcome in [True] * 20 + [False]:
            engine.update(outcome)
        decision = engine.check_stop(StopMode.PROBABILITY, prob_threshold=0.95)
        assert decision.should_stop
        assert decision.leader == "A"
        assert decision.metric > 0.95

    def test_probability_mode_no_stop_when_uncertain(self):
        engine = make_engine()
        for outcome in [True, False, True, False]:
            engine.update(outcome)
        decision = engine.check_stop(StopMode.PROBABILITY, prob_threshold=0.95)
        assert not decision.should_stop

class TestPairedPosteriorRegression:
    def test_three_wins_do_not_cross_95_percent(self):
        e = make_engine()
        for _ in range(3):
            p = e.update(True)
        assert p.prob_a_beats_b == pytest.approx(.9375, abs=1e-12)
        assert p.expected_loss_a == pytest.approx(.0125, abs=1e-12)
        assert not e.check_stop(StopMode.PROBABILITY).should_stop
        assert not e.check_stop(loss_threshold=.01).should_stop
        assert e.check_stop().metric == p.expected_loss_a

    def test_eight_three_and_seed_invariance(self):
        for seed in (0, 99):
            e = make_engine(seed=seed)
            for outcome in [True]*8 + [False]*3:
                p = e.update(outcome)
            assert p.prob_a_beats_b == pytest.approx(.927001953125)
            assert p.expected_loss_a == pytest.approx(.009108323317307692)
            assert e.prob_a_beats_b() == e.prob_a_beats_b()

    def test_asymmetric_prior_is_complementary(self):
        e = make_engine(prior_alpha=2, prior_beta=5)
        assert e._posterior_params() == ((2, 5), (5, 2))
        assert e.leader == "B"
        a, b = e._sample_posteriors()
        assert np.allclose(a+b, 1)
        assert e.expected_loss("A") - e.expected_loss("B") == pytest.approx(1-2*2/7)

    def test_loss_matches_independent_numerical_quadrature(self):
        from scipy.integrate import quad
        from scipy.stats import beta
        for wins, losses in [(0,0), (2,7), (8,3), (20,1)]:
            e = make_engine()
            e.wins_a, e.wins_b = wins, losses
            for variant in ("A", "B"):
                sign = 1 if variant == "A" else -1
                exact = quad(lambda p: max(sign*(1-2*p),0)*beta.pdf(p,wins+1,losses+1),0,1,points=[.5])[0]
                assert e.expected_loss(variant) == pytest.approx(exact, abs=1e-10)

    @pytest.mark.parametrize("a,b", [(0,1), (1,-1), (float("nan"),1)])
    def test_invalid_priors(self, a, b):
        with pytest.raises(ValueError):
            make_engine(prior_alpha=a, prior_beta=b)
