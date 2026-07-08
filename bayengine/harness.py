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

    def run_query(self, query: str, config_a: PromptConfig, config_b: PromptConfig) -> PairedResponse:
        response_a = self.client.complete(
            model=self.target_model,
            system=config_a.system_prompt,
            user=query,
            max_tokens=self.max_tokens,
        )
        response_b = self.client.complete(
            model=self.target_model,
            system=config_b.system_prompt,
            user=query,
            max_tokens=self.max_tokens,
        )
        return PairedResponse(query=query, response_a=response_a, response_b=response_b)

    def iter_pairs(
        self, queries: Iterable[str], config_a: PromptConfig, config_b: PromptConfig
    ) -> Iterator[PairedResponse]:
        """Lazily yield paired responses so sequential testing can stop early
        without spending API calls on queries it will never judge."""
        for query in queries:
            yield self.run_query(query, config_a, config_b)
