"""--dry-run must estimate calls/cost and exit without any network activity."""

import socket
import sys

import pytest

import run_eval


class _NetworkBlocked(RuntimeError):
    pass


@pytest.fixture
def no_network(monkeypatch):
    """Make any socket creation (the floor under every HTTP client) explode."""

    def _blocked(*args, **kwargs):
        raise _NetworkBlocked("network access attempted during --dry-run")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def test_dry_run_prints_estimate_and_makes_no_network_calls(
    no_network, monkeypatch, capsys
):
    monkeypatch.chdir(__import__("pathlib").Path(run_eval.__file__).parent)
    monkeypatch.setattr(
        sys, "argv", ["run_eval.py", "--dry-run", "--queries", "queries.json"]
    )
    run_eval.main()  # would raise _NetworkBlocked if anything touched a socket

    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "estimated call count:" in out
    assert "48 total" in out          # 12 queries x 2 configs + 12 x 2 judge votes
    assert "estimated judge cost:" in out
    assert "$0.0240" in out           # 24 judge calls x $0.001 default


def test_dry_run_respects_cost_and_query_args(no_network, monkeypatch, capsys):
    monkeypatch.chdir(__import__("pathlib").Path(run_eval.__file__).parent)
    monkeypatch.setattr(
        sys, "argv",
        ["run_eval.py", "--dry-run", "--queries", "queries.json",
         "--max-queries", "5", "--cost-per-call", "0.01"],
    )
    run_eval.main()
    out = capsys.readouterr().out
    assert "20 total" in out          # 5 x 2 + 5 x 2
    assert "$0.1000" in out           # 10 judge calls x $0.01


def test_offline_cli_persists_exact_pairs_and_annotation_workflow(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from bayengine.fakes import FakeJudgeClient, FakeTargetClient
    from bayengine.report import _report_from_json, infer_agreement
    root = Path(run_eval.__file__).parent
    monkeypatch.setattr(run_eval, "load_dotenv", lambda: None)
    monkeypatch.setattr(run_eval, "build_clients", lambda args: (
        FakeTargetClient(), "claude-haiku-4-5", FakeJudgeClient(), "gpt-5.2"))
    out = tmp_path / "run.json"
    md = tmp_path / "run.md"
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--pair", "reasoning-vs-direct", "--queries", str(root/"queries.json"),
        "--configs", str(root/"configs.json"), "--human-labels", str(tmp_path/"absent.json"),
        "--out", str(out), "--final-report", str(md)])
    run_eval.main()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["min_trials"] == 3
    assert data["trajectory"][-1]["prob_a_beats_b"] == .9375
    assert data["judgments"][0]["response_a"]
    template_path = out.with_suffix(".annotations.json")
    template = json.loads(template_path.read_text(encoding="utf-8"))
    assert all(value is None for value in template["labels"].values())
    assert "winner" not in template["items"][0]
    # Synthetic annotations test mechanics only, not evidence of human validation.
    template["labels"] = {key: "A" for key in template["labels"]}
    template_path.write_text(json.dumps(template), encoding="utf-8")
    replay = _report_from_json(str(out))
    assert infer_agreement(replay, str(template_path)).n == 3
    assert md.exists()
