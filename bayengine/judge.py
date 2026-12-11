"""LLM-as-judge with mandatory position-swap correction.

Every pairwise comparison is judged twice with A/B presentation order
swapped (PRD §2 — mandatory, not optional). If the two votes disagree, the
judgment is flagged as order-inconsistent and excluded from the Bayesian
update; the disagreement rate is reported so the user can see how much of
the signal was order inconsistency.

Self-preference bias is enforced structurally: constructing a judge whose
model family matches the tested model's family raises SelfPreferenceError.
"""

from __future__ import annotations

import re
import hashlib
import json
from dataclasses import dataclass

from bayengine.llm import LLMClient, model_family

JUDGE_SYSTEM_PROMPT = """You are an impartial judge comparing two AI assistant responses to the same user query. Decide which response is better overall: more helpful, accurate, relevant, and clear.

Do not let the length of a response, the order of presentation, or stylistic flourishes sway you — judge on substance.

Reply with EXACTLY one character: "1" if the FIRST response is better, "2" if the SECOND response is better. You must pick one; ties are not allowed. Do not explain."""

JUDGE_USER_TEMPLATE = """[User Query]
{query}

[Response 1]
{first}

[Response 2]
{second}

Which response is better? Reply with exactly "1" or "2"."""


def response_pair_id(query: str, response_a: str, response_b: str) -> str:
    """Identity includes the exact text and arm order, never just the query."""
    payload = json.dumps([query, response_a, response_b], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SelfPreferenceError(ValueError):
    """Raised when the judge model shares a family with the tested model."""


@dataclass(frozen=True)
class PairJudgment:
    """Outcome of one position-swap-corrected pairwise judgment."""

    query: str
    vote_original: str | None  # 'A' | 'B' | None (unparseable), A shown first
    vote_swapped: str | None   # 'A' | 'B' | None, B shown first
    winner: str | None         # 'A' | 'B' if both votes agree, else None
    consistent: bool           # True when both votes agree
    len_a: int                 # response A length in characters
    len_b: int                 # response B length in characters
    response_a: str | None = None
    response_b: str | None = None
    pair_id: str | None = None


class PairwiseJudge:
    """Judges response pairs with a model from a different family.

    `target_model` may be a single model id (v1, two prompts on one model)
    or an iterable of ids (model-vs-model): the judge family must differ
    from EVERY arm's family, otherwise the judge could exhibit
    self-preference toward the arm it shares a lineage with.
    """

    def __init__(self, client: LLMClient, judge_model: str, target_model):
        judge_family = model_family(judge_model)
        targets = [target_model] if isinstance(target_model, str) else list(target_model)
        for target in targets:
            target_family = model_family(target)
            if judge_family == target_family:
                raise SelfPreferenceError(
                    f"Judge model {judge_model!r} (family {judge_family!r}) must not share "
                    f"a family with compared model {target!r} (family {target_family!r}); "
                    "self-preference bias would contaminate the comparison."
                )
        self.client = client
        self.judge_model = judge_model

    def _vote(self, query: str, first: str, second: str) -> int | None:
        """Ask the judge once; return 1 or 2, or None if unparseable."""
        raw = self.client.complete(
            model=self.judge_model,
            system=JUDGE_SYSTEM_PROMPT,
            user=JUDGE_USER_TEMPLATE.format(query=query, first=first, second=second),
            # Generous budget: thinking judge models (e.g. Gemini 2.5) spend
            # tokens on internal reasoning before emitting the "1"/"2" verdict.
            max_tokens=2048,
        )
        # Some models (e.g. Gemma) leak reasoning into the content as
        # <thought>...</thought> blocks; digits inside them are not verdicts.
        raw = re.sub(r"<thought>.*?</thought>", "", raw, flags=re.DOTALL)
        if "<thought>" in raw:
            return None  # reasoning truncated mid-thought — no reliable verdict
        match = re.fullmatch(r"[12]", raw.strip())
        return int(match.group()) if match else None

    def judge_pair(self, query: str, response_a: str, response_b: str) -> PairJudgment:
        """Judge one pair twice — once per presentation order — and combine."""
        # Order 1: A first, B second.
        vote1 = self._vote(query, response_a, response_b)
        vote_original = {1: "A", 2: "B"}.get(vote1)
        # Order 2 (swapped): B first, A second.
        vote2 = self._vote(query, response_b, response_a)
        vote_swapped = {1: "B", 2: "A"}.get(vote2)

        consistent = vote_original is not None and vote_original == vote_swapped
        return PairJudgment(
            query=query,
            vote_original=vote_original,
            vote_swapped=vote_swapped,
            winner=vote_original if consistent else None,
            consistent=consistent,
            response_a=response_a, response_b=response_b,
            pair_id=response_pair_id(query, response_a, response_b),
            len_a=len(response_a),
            len_b=len(response_b),
        )
