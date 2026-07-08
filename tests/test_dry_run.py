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
