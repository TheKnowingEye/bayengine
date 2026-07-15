"""Test harness: run two prompt configurations against one target model.

v1 scope (PRD): two prompts, same underlying model. The comparison axis is
the *system prompt*; the model is held fixed so differences are attributable
to the prompt. Extension point: swap `PromptConfig` for a richer config type
(model-vs-model, RAG-vs-RAG) without touching the judge or the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from bayengine.llm import LLMClient


@dataclass(frozen=True)
class PromptConfig:
    """One arm of the comparison: a named system prompt."""

    name: str
    system_prompt: str


@dataclass(frozen=True)
class ArmConfig(PromptConfig):
    """A comparison arm that may override the harness's model and client —
    the extension point for model-vs-model comparison (PRD v2 §1). With
    model/client left None it behaves exactly like a PromptConfig."""

    model: "str | None" = None
    client: "LLMClient | None" = None


@dataclass(frozen=True)
class PairedResponse:
    """Both configurations' responses to the same query."""

    query: str
    response_a: str
    response_b: str


class TestHarness:
    """Runs each query through both prompt configurations on one model."""

    __test__ = False  # not a pytest test class, despite the name

    def __init__(self, client: LLMClient, target_model: str, max_tokens: int = 1024):
        self.client = client
        self.target_model = target_model
        self.max_tokens = max_tokens

    def _arm_response(self, query: str, config: PromptConfig) -> str:
        # ArmConfig may carry its own model/client (model-vs-model); plain
        # PromptConfig arms fall back to the harness defaults (v1 behavior).
        client = getattr(config, "client", None) or self.client
        model = getattr(config, "model", None) or self.target_model
        return client.complete(
            model=model,
            system=config.system_prompt,
            user=query,
            max_tokens=self.max_tokens,
        )

    def run_query(self, query: str, config_a: PromptConfig, config_b: PromptConfig) -> PairedResponse:
        return PairedResponse(
            query=query,
            response_a=self._arm_response(query, config_a),
            response_b=self._arm_response(query, config_b),
        )

    def iter_pairs(
        self, queries: Iterable[str], config_a: PromptConfig, config_b: PromptConfig
    ) -> Iterator[PairedResponse]:
        """Lazily yield paired responses so sequential testing can stop early
        without spending API calls on queries it will never judge."""
        for query in queries:
            yield self.run_query(query, config_a, config_b)
