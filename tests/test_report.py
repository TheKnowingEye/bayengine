"""Tests for the final report generator: every required field present in the
markdown file, and the trajectory plot saved as a real image."""

from pathlib import Path

from bayengine.bayes import BetaBinomialEngine, StopMode
from bayengine.harness import PromptConfig, TestHarness
from bayengine.judge import PairwiseJudge
from bayengine.report import plot_trajectory, write_final_report
from bayengine.runner import SequentialEvaluation
from bayengine.validation import validate_agreement


class FakeTargetClient:
    def complete(self, *, model, system, user, max_tokens=1024):
        if "helpful" in system:
            return f"GOOD long detailed answer about {user} " * 3
        return f"short: {user}"


class FakeJudgeClient:
    def complete(self, *, model, system, user, max_tokens=1024):
        first = user.split("[Response 1]")[1].split("[Response 2]")[0]
        return "1" if "GOOD" in first else "2"


def build_report():
    harness = TestHarness(FakeTargetClient(), target_model="claude-haiku-4-5")
    judge = PairwiseJudge(FakeJudgeClient(), "gpt-5.2", "claude-haiku-4-5")
    engine = BetaBinomialEngine(mc_samples=50_000, seed=3)
    evaluation = SequentialEvaluation(
        harness, judge, engine, stop_mode=StopMode.EXPECTED_LOSS,
        loss_threshold=0.05, verbose=False,
    )
    return evaluation.run(
        [f"q{i}" for i in range(10)],
        PromptConfig("helpful", "helpful prompt"),
        PromptConfig("terse", "terse prompt"),
    )


def test_plot_saves_image(tmp_path):
    report = build_report()
    out = tmp_path / "traj.png"
    plot_trajectory(report, str(out))
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic bytes
    assert out.stat().st_size > 5_000


def test_final_report_contains_every_required_field(tmp_path):
    report = build_report()
    judge_labels = [j.winner for j in report.judgments if j.winner]
    human_labels = ["A"] * len(judge_labels)  # human agrees with judge (all A wins)
    agreement = validate_agreement(judge_labels, human_labels)

    md_path = tmp_path / "final_report.md"
    png_path = tmp_path / "trajectory.png"
    write_final_report(report, agreement, str(md_path), str(png_path))

    assert png_path.exists()
    text = md_path.read_text(encoding="utf-8")
    # Every field the goal requires:
    assert "Query count at stop" in text
    assert "Final P(A beats B)" in text
    assert "Final expected loss" in text
    assert "Position-swap disagreement rate" in text
    assert "Longer response win rate" in text          # length-bias breakdown
    assert "Cohen's Kappa" in text
    assert "Wilson" in text
    assert agreement.band in text
    assert "trajectory.png" in text                    # plot embedded


def test_report_does_not_claim_human_equivalence(tmp_path):
    report = build_report()
    agreement = validate_agreement(list("ABAB"), list("ABAB"))
    out = tmp_path / "r.md"
    write_final_report(report, agreement, str(out), str(tmp_path / "t.png"))
    text = out.read_text(encoding="utf-8")
    assert "human-like" not in text
    assert "z-score" not in text
    assert "Wilson" in text
    assert "descriptive only" in text


def test_report_without_human_labels_notes_skip(tmp_path):
    report = build_report()
    md_path = tmp_path / "r.md"
    write_final_report(report, None, str(md_path), str(tmp_path / "t.png"))
    assert "validation skipped" in md_path.read_text(encoding="utf-8")


def test_replay_ignores_stale_metrics_and_restores_nondefault_mode(tmp_path):
    import json
    from bayengine.report import _report_from_json
    from dataclasses import asdict
    from bayengine.judge import PairJudgment
    data = {"judgments": [asdict(PairJudgment(str(i),"A","A","A",True,4,3)) for i in range(3)],
            "target_model":"claude", "judge_model":"gpt", "leader":"B",
            "final_prob_a_beats_b":1, "final_expected_loss_leader":0,
            "trajectory":[], "stop_at_n":1,
            "stop_mode":"probability", "prob_threshold":.99}
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    r = _report_from_json(str(path))
    assert r.final_prob_a_beats_b == .9375
    assert r.stop_at_n is None
    assert r.stop_decision.threshold == .99
    assert r.alt_stop_decision.mode is StopMode.EXPECTED_LOSS
    assert r.anytime is not None


def test_empty_run_report_is_renderable(tmp_path):
    from dataclasses import replace
    r = replace(build_report(), trajectory=[], judgments=[], stop_at_n=None)
    out = tmp_path / "empty.md"
    write_final_report(r, None, str(out), str(tmp_path / "no.png"))
    assert "No retained judgments" in out.read_text(encoding="utf-8")
