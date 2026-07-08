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
    assert "Expected loss at stop" in text
    assert "Position-bias disagreement rate" in text
    assert "Longer response win rate" in text          # length-bias breakdown
    assert "Cohen's Kappa" in text
    assert "z-score" in text
    assert agreement.band in text
    assert "trajectory.png" in text                    # plot embedded


def test_warning_banner_precedes_result_when_judge_unreliable(tmp_path):
    report = build_report()
    judge_labels = [j.winner for j in report.judgments if j.winner]
    # Human disagrees with the judge on everything -> kappa well below the
    # 0.75 baseline -> z < -1 -> "below expected agreement".
    human_labels = ["B" if w == "A" else "A" for w in judge_labels]
    agreement = validate_agreement(judge_labels, human_labels)
    assert agreement.band == "below expected agreement"  # test premise

    md_path = tmp_path / "warned.md"
    write_final_report(report, agreement, str(md_path), str(tmp_path / "t.png"))
    text = md_path.read_text(encoding="utf-8")

    warning_pos = text.find("WARNING — judge failed its reliability check")
    result_pos = text.find("Final P(A beats B)")
    assert warning_pos != -1, "warning banner missing"
    assert result_pos != -1
    assert warning_pos < result_pos, "warning must appear above the win-probability result"
    # The banner itself must carry the numbers and the caution.
    banner = text[warning_pos:result_pos]
    assert f"{agreement.kappa:.3f}" in banner
    assert f"{agreement.z_score:+.2f}" in banner
    assert "caution" in banner


def test_no_warning_banner_when_judge_human_like(tmp_path):
    report = build_report()
    judge_labels = [j.winner for j in report.judgments if j.winner]
    # Human agrees with the judge -> degenerate perfect kappa = 1.0, but with
    # n small enough that z stays within +/-1 -> "human-like".
    # (kappa=1, baseline=0.75: z = 0.25 / sqrt(0.25/n) = 0.5*sqrt(n); n<=3 -> z<1.)
    agreement = validate_agreement(judge_labels[:3], judge_labels[:3])
    assert agreement.band == "human-like"  # test premise

    md_path = tmp_path / "clean.md"
    write_final_report(report, agreement, str(md_path), str(tmp_path / "t.png"))
    text = md_path.read_text(encoding="utf-8")
    assert "WARNING" not in text
    assert "reliability check" not in text
    # Normal reporting still present.
    assert "Final P(A beats B)" in text
    assert "Cohen's Kappa" in text


def test_report_without_human_labels_notes_skip(tmp_path):
    report = build_report()
    md_path = tmp_path / "r.md"
    write_final_report(report, None, str(md_path), str(tmp_path / "t.png"))
    assert "validation skipped" in md_path.read_text(encoding="utf-8")
