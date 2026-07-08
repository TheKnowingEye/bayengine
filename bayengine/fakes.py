"""Fake LLM clients for tests and the dashboard's offline test mode.

Mirrors the dummy clients used across the test suite: the fake target makes
config A produce marked 'GOOD' responses, and the fake judge prefers the
response containing the marker regardless of presentation order (so its
verdicts survive the position swap). No network access anywhere.
"""

from __future__ import annotations

FAKE_TARGET_MODEL = "claude-haiku-4-5"
FAKE_JUDGE_MODEL = "gpt-5.2"  # different family from the fake target


class FakeTargetClient:
    """Responses depend only on the system prompt: a prompt that asks for
    reasoning/detail produces the marked 'GOOD' response the fake judge
    prefers. (Discriminator chosen to split the dashboard's two default
    prompts: A says 'explain your reasoning', B says 'direct answers'.)"""

    def complete(self, *, model, system, user, max_tokens=1024):
        if "reasoning" in system.lower() or "detail" in system.lower():
            return f"GOOD thorough answer to: {user} — with caveats and structure. " * 2
        return f"short: {user}"


class FakeJudgeClient:
    """Prefers the response containing 'GOOD', order-independent."""

    def complete(self, *, model, system, user, max_tokens=1024):
        first = user.split("[Response 1]")[1].split("[Response 2]")[0]
        return "1" if "GOOD" in first else "2"
