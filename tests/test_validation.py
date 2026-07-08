"""Tests for Cohen's Kappa and the z-score normalized comparison (PRD §4)."""

import math

import pytest

from bayengine.validation import AgreementResult, cohens_kappa, validate_agreement


class TestCohensKappa:
    def test_perfect_agreement(self):
        assert cohens_kappa(list("ABABAB"), list("ABABAB")) == pytest.approx(1.0)

    def test_hand_computed_contingency(self):
        # 10 items: judge marginals 6A/4B; human marginals 6A/4B.
        judge = ["A", "A", "A", "A", "A", "A", "B", "B", "B", "B"]
        human = ["A", "A", "A", "A", "A", "B", "B", "B", "B", "A"]
        # Agreements: items 1-5 (A/A) and 7-9 (B/B) -> 8, so p_o = 0.8.
        # p_e = (6/10)(6/10) + (4/10)(4/10) = 0.36 + 0.16 = 0.52.
        # kappa = (0.8 - 0.52) / (1 - 0.52) = 0.28 / 0.48 = 7/12.
        assert cohens_kappa(judge, human) == pytest.approx(7 / 12)

    def test_chance_level_agreement_is_zero(self):
        # Independent-looking raters where observed == expected agreement.
        judge = ["A", "A", "B", "B"]
        human = ["A", "B", "A", "B"]
        # p_o = 0.5; marginals 50/50 each -> p_e = 0.5 -> kappa = 0.
        assert cohens_kappa(judge, human) == pytest.approx(0.0)

    def test_degenerate_single_category(self):
        # Both raters always say A: perfect but chance-degenerate (p_e = 1).
        assert cohens_kappa(["A"] * 5, ["A"] * 5) == 1.0
        # One rater constant, disagreements exist, p_e < 1: normal formula.
        k = cohens_kappa(["A"] * 4, ["A", "A", "A", "B"])
        assert k == pytest.approx(0.0)  # constant rater carries no information

    def test_input_validation(self):
        with pytest.raises(ValueError):
            cohens_kappa(["A"], ["A", "B"])
        with pytest.raises(ValueError):
            cohens_kappa([], [])


class TestZScore:
    def test_formula_matches_prd(self):
        # kappa will be 1.0 (perfect agreement), n=8, baseline 0.75:
        # SE = sqrt((1-0.75)/8) = sqrt(0.03125), z = 0.25/SE.
        result = validate_agreement(list("ABABABAB"), list("ABABABAB"))
        expected_se = math.sqrt(0.25 / 8)
        assert result.standard_error == pytest.approx(expected_se)
        assert result.z_score == pytest.approx((1.0 - 0.75) / expected_se)

    def test_human_like_band(self):
        # 9/10 agreements, judge 6A/4B vs human 7A/3B:
        # p_o = 0.9, p_e = 0.6*0.7 + 0.4*0.3 = 0.54, kappa = 0.36/0.46 ~= 0.783.
        # SE = sqrt(0.25/10) ~= 0.158, z = (0.783-0.75)/0.158 ~= +0.21 -> |z| < 1.
        judge = ["A", "A", "A", "A", "A", "A", "B", "B", "B", "B"]
        human = ["A", "A", "A", "A", "A", "A", "B", "B", "B", "A"]
        result = validate_agreement(judge, human)
        assert result.kappa == pytest.approx(0.36 / 0.46)
        assert abs(result.z_score) < 1
        assert result.band == "human-like"

    def test_super_consistent_band_is_flagged(self):
        # Perfect agreement over n=8 -> z = +1.41 > 1.
        result = validate_agreement(list("ABABABAB"), list("ABABABAB"))
        assert result.z_score > 1
        assert result.band == "super-consistent"
        # PRD: must explicitly warn this is a flag to investigate, not a win.
        assert "INVESTIGATE" in result.note.upper()
        assert "shortcut" in result.note

    def test_below_expected_band(self):
        # Chance-level kappa = 0 over n=8 -> z = -0.75/0.177 ~= -4.2 < -1.
        judge = ["A", "A", "B", "B"] * 2
        human = ["A", "B", "A", "B"] * 2
        result = validate_agreement(judge, human)
        assert result.z_score < -1
        assert result.band == "below expected agreement"
        assert "unreliable" in result.note

    def test_render_contains_key_numbers(self):
        result = validate_agreement(list("ABAB"), list("ABAB"))
        text = result.render()
        assert "kappa=1.000" in text
        assert "baseline=0.75" in text
