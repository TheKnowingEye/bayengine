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
        assert cohens_kappa(["A"] * 5, ["A"] * 5) is None
        # One rater constant, disagreements exist, p_e < 1: normal formula.
        k = cohens_kappa(["A"] * 4, ["A", "A", "A", "B"])
        assert k == pytest.approx(0.0)  # constant rater carries no information

    def test_input_validation(self):
        with pytest.raises(ValueError):
            cohens_kappa(["A"], ["A", "B"])
        with pytest.raises(ValueError):
            cohens_kappa([], [])


class TestDescriptiveAgreement:
    def test_wilson_known_value_and_no_human_equivalence_claim(self):
        result = validate_agreement(list("ABAB"), list("ABAB"))
        assert result.kappa == 1.0
        assert result.accuracy == 1.0
        assert result.accuracy_ci95 == pytest.approx((0.510109, 1.0), abs=1e-6)
        assert result.band == "descriptive only"
        assert "baseline" in result.note
        assert "Wilson" in result.render()

    def test_low_agreement_is_reported_without_fabricated_z_score(self):
        result = validate_agreement(list("AABB"), list("BBAA"))
        assert result.kappa == -1
        assert result.accuracy == 0
        assert not hasattr(result, "z_score")

    def test_pair_identity_rejects_legacy_changed_and_swapped_responses(self):
        from dataclasses import replace
        from bayengine.fakes import FakeJudgeClient
        from bayengine.judge import PairwiseJudge
        from bayengine.validation import agreement_for_judgments, annotation_template
        j = PairwiseJudge(FakeJudgeClient(), "gpt-5.2", "claude-haiku-4-5").judge_pair("q", "GOOD answer", "bad")
        # Identity/provenance tests do not depend on the fake judge's preference.
        j = replace(j, winner="A", consistent=True)
        doc = annotation_template([j])
        assert "winner" not in doc["items"][0]
        assert agreement_for_judgments([j], doc) is None
        doc["labels"][j.pair_id] = "A"
        assert agreement_for_judgments([j], doc).accuracy == 1
        assert agreement_for_judgments([replace(j, response_a="different")], doc) is None
        assert agreement_for_judgments([replace(j, response_a=j.response_b, response_b=j.response_a)], doc) is None
        assert agreement_for_judgments([j], {"q": "A"}) is None
        assert agreement_for_judgments([j, j], doc).n == 1
        doc["labels"][j.pair_id] = "C"
        with pytest.raises(ValueError):
            agreement_for_judgments([j], doc)
