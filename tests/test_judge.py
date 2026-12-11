"""Tests for the pairwise judge: family enforcement, position-swap logic,
and length logging. Uses fake LLM clients (unit tests only — the end-to-end
run uses the real judge output, no mocking there)."""

import pytest

from bayengine.judge import PairwiseJudge, SelfPreferenceError
from bayengine.llm import model_family


class FirstPositionBiasedClient:
    """Always votes for whichever response is shown first — pure position
    bias. The swap correction must catch this as a disagreement."""

    def complete(self, *, model, system, user, max_tokens=1024):
        return "1"


class SubstanceBasedClient:
    """Prefers the response containing the marker string, regardless of
    presentation order — a consistent judge."""

    def __init__(self, marker: str):
        self.marker = marker

    def complete(self, *, model, system, user, max_tokens=1024):
        first = user.split("[Response 1]")[1].split("[Response 2]")[0]
        return "1" if self.marker in first else "2"


class GarbageClient:
    """Returns unparseable output."""

    def complete(self, *, model, system, user, max_tokens=1024):
        return "hmm, tough call!"


class TestFamilyEnforcement:
    def test_same_family_raises(self):
        with pytest.raises(SelfPreferenceError):
            PairwiseJudge(
                client=SubstanceBasedClient("x"),
                judge_model="claude-opus-4-8",
                target_model="claude-haiku-4-5",
            )

    def test_different_family_allowed(self):
        judge = PairwiseJudge(
            client=SubstanceBasedClient("x"),
            judge_model="gpt-5.2",
            target_model="claude-haiku-4-5",
        )
        assert judge.judge_model == "gpt-5.2"

    def test_multi_arm_refuses_when_judge_matches_either_arm(self):
        # Model-vs-model (PRD v2 §1): judge family must differ from EVERY arm.
        arms = ["claude-haiku-4-5", "gemini-2.5-flash-lite"]
        # Judge shares family with the SECOND arm — must refuse.
        with pytest.raises(SelfPreferenceError):
            PairwiseJudge(SubstanceBasedClient("x"), "gemini-2.5-pro", arms)
        # Judge shares family with the FIRST arm — must refuse too.
        with pytest.raises(SelfPreferenceError):
            PairwiseJudge(SubstanceBasedClient("x"), "claude-sonnet-5", arms)
        # Third family (gemma is a distinct lineage from gemini) — allowed.
        judge = PairwiseJudge(SubstanceBasedClient("x"), "gemma-4-26b-a4b-it", arms)
        assert judge.judge_model == "gemma-4-26b-a4b-it"

    def test_gemma_is_a_distinct_family_from_gemini(self):
        assert model_family("gemma-4-26b-a4b-it") == "gemma"
        assert model_family("gemini-2.5-flash") == "gemini"

    def test_openrouter_style_ids_normalized(self):
        assert model_family("openai/gpt-4o") == "gpt"
        assert model_family("anthropic/claude-sonnet-5") == "claude"
        with pytest.raises(SelfPreferenceError):
            PairwiseJudge(
                client=SubstanceBasedClient("x"),
                judge_model="anthropic/claude-sonnet-5",
                target_model="claude-haiku-4-5",
            )


class TestPositionSwap:
    def test_position_biased_judge_flagged_as_disagreement(self):
        judge = PairwiseJudge(FirstPositionBiasedClient(), "gpt-5.2", "claude-haiku-4-5")
        j = judge.judge_pair("q", "response alpha", "response beta")
        # First call (A first) votes A; swapped call (B first) votes B.
        assert j.vote_original == "A"
        assert j.vote_swapped == "B"
        assert not j.consistent
        assert j.winner is None

    def test_substance_based_judge_consistent_winner_a(self):
        judge = PairwiseJudge(SubstanceBasedClient("GOOD"), "gpt-5.2", "claude-haiku-4-5")
        j = judge.judge_pair("q", "GOOD answer", "bad answer")
        assert j.consistent
        assert j.winner == "A"

    def test_substance_based_judge_consistent_winner_b(self):
        judge = PairwiseJudge(SubstanceBasedClient("GOOD"), "gpt-5.2", "claude-haiku-4-5")
        j = judge.judge_pair("q", "bad answer", "GOOD answer")
        assert j.consistent
        assert j.winner == "B"

    def test_unparseable_votes_treated_as_disagreement(self):
        judge = PairwiseJudge(GarbageClient(), "gpt-5.2", "claude-haiku-4-5")
        j = judge.judge_pair("q", "a", "b")
        assert j.vote_original is None
        assert not j.consistent
        assert j.winner is None

    def test_thought_tags_stripped_before_parsing(self):
        class LeakyThoughtClient:
            """Emits reasoning with misleading digits before the verdict."""

            def complete(self, *, model, system, user, max_tokens=1024):
                first = user.split("[Response 1]")[1].split("[Response 2]")[0]
                verdict = "1" if "GOOD" in first else "2"
                return f"<thought>Response 2 is shorter... or is 1 better?</thought>{verdict}"

        judge = PairwiseJudge(LeakyThoughtClient(), "gemma-4-26b-a4b-it", "claude-haiku-4-5")
        j = judge.judge_pair("q", "GOOD answer", "bad answer")
        assert j.consistent
        assert j.winner == "A"

    def test_truncated_thought_is_unparseable(self):
        class TruncatedThoughtClient:
            def complete(self, *, model, system, user, max_tokens=1024):
                return "<thought>The user wants 1 or 2, and I think"  # hit max_tokens

        judge = PairwiseJudge(TruncatedThoughtClient(), "gpt-5.2", "claude-haiku-4-5")
        j = judge.judge_pair("q", "a", "b")
        assert j.winner is None
        assert not j.consistent

    def test_lengths_logged(self):
        judge = PairwiseJudge(SubstanceBasedClient("GOOD"), "gpt-5.2", "claude-haiku-4-5")
        j = judge.judge_pair("q", "GOOD" * 10, "no")
        assert j.len_a == 40
        assert j.len_b == 2


@pytest.mark.parametrize("raw", ["Response 1 is worse; choose 2", "12", "I choose 2", "<thought>1"])
def test_ambiguous_judge_output_is_not_a_vote(raw):
    class Client:
        def complete(self, **kwargs):
            return raw
    assert PairwiseJudge(Client(), "gpt-5.2", "claude-haiku-4-5")._vote("q", "a", "b") is None
