"""LLM client abstraction and model-family detection.

The family check is the structural enforcement of self-preference-bias
mitigation: the judge model must come from a different family than the
model under test (PRD §2). Family here means the model *maker's* lineage
(claude, gpt, gemini, ...), since self-preference bias operates at that
level, not at the size-tier level.
"""

from __future__ import annotations

import os
from typing import Protocol

# Prefix -> family. Order matters: first match wins.
_FAMILY_PREFIXES: list[tuple[str, str]] = [
    ("claude", "claude"),
    ("anthropic.claude", "claude"),
    ("gpt", "gpt"),
    ("o1", "gpt"),
    ("o3", "gpt"),
    ("o4", "gpt"),
    ("chatgpt", "gpt"),
    ("gemini", "gemini"),
    # Gemma is a distinct model family (separate open-weights lineage) but
    # shares a vendor with Gemini — a Gemma judge over a Gemini arm is
    # structurally allowed yet carries residual same-vendor style risk;
    # reports should surface the vendor overlap.
    ("gemma", "gemma"),
    ("llama", "llama"),
    ("meta-llama/", "llama"),
    ("mistral", "mistral"),
    ("mixtral", "mistral"),
    ("deepseek", "deepseek"),
    ("grok", "grok"),
    ("qwen", "qwen"),
]


def model_family(model_id: str) -> str:
    """Return the family of a model id, e.g. 'claude-haiku-4-5' -> 'claude'.

    OpenRouter-style ids ('openai/gpt-4o') are normalized by dropping the
    provider segment. Unknown models fall back to the first token of the id
    so that two unknown-but-identical prefixes still collide.
    """
    norm = model_id.lower().strip()
    if "/" in norm:  # openrouter-style "provider/model"
        norm = norm.split("/", 1)[1]
    for prefix, family in _FAMILY_PREFIXES:
        if norm.startswith(prefix):
            return family
    return norm.split("-")[0]


class LLMClient(Protocol):
    """Minimal completion interface. Implementations must be synchronous."""

    def complete(self, *, model: str, system: str, user: str, max_tokens: int = 1024) -> str:
        """Run a single-turn completion and return the response text."""
        ...


class AnthropicClient:
    """LLMClient backed by the official Anthropic SDK."""

    def __init__(self, api_key: str | None = None):
        import anthropic

        # Zero-arg constructor resolves ANTHROPIC_API_KEY / auth profiles.
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(self, *, model: str, system: str, user: str, max_tokens: int = 1024) -> str:
        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAICompatClient:
    """LLMClient for any OpenAI-compatible chat-completions endpoint.

    Covers OpenAI, OpenRouter, and Gemini's OpenAI-compat surface — used for
    the judge when the tested model is a Claude model, so the judge family
    differs structurally. Uses stdlib urllib to avoid an extra dependency.
    """

    _BASE_URLS = {
        "openai": "https://api.openai.com/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    }

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        min_interval: float = 0.0,
    ):
        self._api_key = api_key
        self._base_url = self._BASE_URLS.get(base_url, base_url).rstrip("/")
        # Proactive pacing for strict free-tier RPM limits (e.g. Gemini free
        # tier ~10 requests/min): wait at least this many seconds between calls.
        self._min_interval = min_interval
        self._last_request = 0.0

    @classmethod
    def from_env(cls) -> "OpenAICompatClient | None":
        """Build a client from whichever second-provider key is set, if any."""
        for env, base in (
            ("OPENAI_API_KEY", "openai"),
            ("OPENROUTER_API_KEY", "openrouter"),
            ("GEMINI_API_KEY", "gemini"),
        ):
            key = os.environ.get(env)
            if key:
                # Gemini free tier enforces ~10 requests/min — pace to stay under.
                interval = 6.5 if base == "gemini" else 0.0
                return cls(key, base, min_interval=interval)
        return None

    def complete(self, *, model: str, system: str, user: str, max_tokens: int = 1024) -> str:
        import json
        import time
        import urllib.error
        import urllib.request

        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        max_attempts = 8
        for attempt in range(1, max_attempts + 1):
            if self._min_interval:
                elapsed = time.monotonic() - self._last_request
                if elapsed < self._min_interval:
                    time.sleep(self._min_interval - elapsed)
                self._last_request = time.monotonic()
            request = urllib.request.Request(
                f"{self._base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                # Thinking models can exhaust max_tokens on reasoning and
                # return a message with no content; treat that as empty.
                return body["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as err:
                # Retry rate limits and transient server errors with backoff.
                if err.code not in (429, 500, 502, 503, 529) or attempt == max_attempts:
                    raise
                retry_after = err.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(10 * 2 ** (attempt - 1), 90)
                time.sleep(delay)
        raise RuntimeError("unreachable")
