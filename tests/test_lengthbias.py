"""Tests for the controlled length-bias regression (PRD v2 §1).

Synthetic data with a KNOWN length-verdict relationship: verify the fitted
coefficient's sign and rough magnitude, and that per-arm standardization
removes the model-style confound a raw analysis falls for.
"""

import numpy as np
import pytest

from bayengine.judge import PairJudgment
from bayengine.runner import LengthBiasSummary, logistic_length_coefficient


def make_judgment(winner, len_a, len_b, query="q"):
    return PairJudgment(
        query=query, vote_original=winner, vote_swapped=winner,
        winner=winner, consistent=True, len_a=int(len_a), len_b=int(len_b),
    )


class TestLogisticFit:
    def test_recovers_known_positive_coefficient(self):
        rng = np.random.default_rng(42)
        true_beta = 1.5
        x = rng.normal(size=500)
        y = (rng.random(500) < 1 / (1 + np.exp(-true_beta * x))).astype(float)
        beta_hat = logistic_length_coefficient(x, y)
        assert 1.0 < beta_hat < 2.0, f"expected ~{true_beta}, got {beta_hat}"

    def test_no_relationship_gives_near_zero(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=500)
        y = (rng.random(500) < 0.5).astype(float)  # verdict independent of length
        beta_hat = logistic_length_coefficient(x, y)
        assert abs(beta_hat) < 0.25, f"expected ~0, got {beta_hat}"

    def test_negative_relationship_gives_negative_sign(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=500)
        y = (rng.random(500) < 1 / (1 + np.exp(2.0 * x))).astype(float)  # beta = -2
        assert logistic_length_coefficient(x, y) < -1.0

    def test_perfect_separation_stays_finite(self):
        x = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
        y = (x > 0).astype(float)  # perfectly separable
        beta_hat = logistic_length_coefficient(x, y)
        assert np.isfinite(beta_hat) and beta_hat > 0


class TestControlledSummary:
    def test_verbosity_biased_judge_detected(self):
        # Judge always picks whichever response is longer relative to its
        # arm's own baseline -> strongly positive controlled coefficient.
        rng = np.random.default_rng(3)
        judgments = []
        for _ in range(60):
            za, zb = rng.normal(), rng.normal()
            len_a = 1000 + 200 * za          # arm A baseline: 1000 +- 200
            len_b = 300 + 60 * zb            # arm B baseline: 300 +- 60 (terser model)
            winner = "A" if za > zb else "B"  # wins on relative verbosity
            judgments.append(make_judgment(winner, len_a, len_b))
        summary = LengthBiasSummary.from_judgments(judgments)
        assert summary.controlled_coefficient is not None
        assert summary.controlled_coefficient > 1.0

    def test_style_confound_controlled_away(self):
        # Arm A is systematically 3x more verbose (model style), but the
        # verdict is INDEPENDENT of relative length. The raw longer-wins
        # rate is dominated by A's style; the controlled coefficient must
        # stay near zero — that's the whole point of standardizing per arm.
        rng = np.random.default_rng(5)
        judgments = []
        for _ in range(80):
            len_a = 1500 + 150 * rng.normal()
            len_b = 500 + 150 * rng.normal()
            winner = "A" if rng.random() < 0.5 else "B"  # coin flip, length-blind
            judgments.append(make_judgment(winner, len_a, len_b))
        summary = LengthBiasSummary.from_judgments(judgments)
        # Raw analysis is confounded: A is longer ~always, wins half the time,
        # so 'longer response won' ~= A's win rate ~= 0.5 by luck of style.
        assert summary.controlled_coefficient is not None
        assert abs(summary.controlled_coefficient) < 0.5

    def test_degenerate_data_yields_note_not_crash(self):
        # One arm sweeps: no outcome variation to regress on.
        sweep = [make_judgment("A", 1000 + i, 500 - i) for i in range(10)]
        summary = LengthBiasSummary.from_judgments(sweep)
        assert summary.controlled_coefficient is None
        assert "no variation" in summary.controlled_note

        # Too few decisive judgments.
        few = [make_judgment("A", 100, 50), make_judgment("B", 60, 80)]
        summary = LengthBiasSummary.from_judgments(few)
        assert summary.controlled_coefficient is None
        assert "too few" in summary.controlled_note
