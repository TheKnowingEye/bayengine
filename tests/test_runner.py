"""End-to-end wiring test with a fake LLM: harness -> judge -> engine.

Simulates a target model where config A produces clearly better responses,
and a substance-based judge. Verifies early stopping, disagreement
accounting, and report contents. (The real-API E2E run is exercised by
run_eval.py, not here.)"""

from bayengine.bayes import BetaBinomialEngine, StopMode
from bayengine.harness import PromptConfig, TestHarness
from bayengine.judge import PairwiseJudge
from bayengine.runner import SequentialEvaluation


class FakeTargetClient:
    """Config A ('helpful' prompt) yields marked good responses."""

    def complete(self, *, model, system, user, max_tokens=1024):
        if "be maximally helpful" in system:
            return f"GOOD detailed answer to: {user}"
        return f"meh: {user}"


class FakeJudgeClient:
    """Prefers responses containing 'GOOD', order-independent."""

    def complete(self, *, model, system, user, max_tokens=1024):
        first = user.split("[Response 1]")[1].split("[Response 2]")[0]
        return "1" if "GOOD" in first else "2"


def test_full_pipeline_stops_early_and_reports():
    harness = TestHarness(FakeTargetClient(), target_model="claude-haiku-4-5")
    judge = PairwiseJudge(FakeJudgeClient(), judge_model="gpt-5.2",
                          target_model="claude-haiku-4-5")
    engine = BetaBinomialEngine(mc_samples=50_000, seed=1)
    evaluation = SequentialEvaluation(
        harness, judge, engine,
        stop_mode=StopMode.EXPECTED_LOSS, loss_threshold=0.05,
        min_trials=3, verbose=False,
    )
    queries = [f"question {i}" for i in range(30)]
    report = evaluation.run(
        queries,
        PromptConfig("helpful", "be maximally helpful"),
        PromptConfig("terse", "be terse"),
    )

    assert report.leader == "A"
    assert report.stopped_early, "clear winner should trigger early stopping"
    assert report.stop_at_n is not None and report.stop_at_n < 30
    # Early stopping must save API work: judged count == trials used.
    assert report.n_queries_judged == report.stop_at_n
    assert report.disagreement_rate == 0.0
    assert report.final_prob_a_beats_b > 0.9
    assert len(report.trajectory) == report.stop_at_n
    rendered = report.render()
    assert "disagreement rate" in rendered
    assert "Length-bias summary" in rendered
    assert "P(A beats B)" in rendered


class PositionBiasedJudgeClient:
    def complete(self, *, model, system, user, max_tokens=1024):
        return "1"  # always prefers first position


def test_disagreements_excluded_from_posterior():
    harness = TestHarness(FakeTargetClient(), target_model="claude-haiku-4-5")
    judge = PairwiseJudge(PositionBiasedJudgeClient(), judge_model="gpt-5.2",
                          target_model="claude-haiku-4-5")
    engine = BetaBinomialEngine(mc_samples=50_000, seed=1)
    evaluation = SequentialEvaluation(harness, judge, engine, verbose=False)
    report = evaluation.run(
        [f"q{i}" for i in range(5)],
        PromptConfig("a", "be maximally helpful"),
        PromptConfig("b", "be terse"),
    )
    assert report.n_queries_judged == 5
    assert report.n_disagreements == 5
    assert report.disagreement_rate == 1.0
    assert engine.n == 0, "flagged judgments must not update the posterior"
    assert not report.stopped_early
