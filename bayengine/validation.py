"""Descriptive agreement on exact response pairs, without assumed human baselines."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass



def cohens_kappa(labels_1: list[str], labels_2: list[str]) -> float | None:
    """Cohen's Kappa between two raters' labels over the same items.

    kappa = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and
    p_e is the agreement expected by chance from each rater's marginals.

    Edge case: if p_e == 1 both raters use a single identical category for
    everything; agreement is trivially perfect but kappa is undefined
    (0/0). We return None: perfect raw agreement does not identify kappa.
    """
    if len(labels_1) != len(labels_2):
        raise ValueError("label lists must be the same length")
    if not labels_1:
        raise ValueError("cannot compute kappa on zero items")

    n = len(labels_1)
    observed = sum(1 for a, b in zip(labels_1, labels_2) if a == b) / n

    marginals_1 = Counter(labels_1)
    marginals_2 = Counter(labels_2)
    categories = set(marginals_1) | set(marginals_2)
    expected = sum(
        (marginals_1[c] / n) * (marginals_2[c] / n) for c in categories
    )

    if math.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1.0 - expected)


@dataclass(frozen=True)
class AgreementResult:
    n: int
    kappa: float | None
    accuracy: float
    accuracy_ci95: tuple[float, float]
    band: str = "descriptive only"
    note: str = ("No human-level reliability claim: no independent second-human "
                 "baseline was measured. Small samples are especially uncertain.")

    @property
    def kappa_text(self) -> str:
        return "undefined (constant identical labels)" if self.kappa is None else f"{self.kappa:.3f}"

    def render(self) -> str:
        lo, hi = self.accuracy_ci95
        return (f"n={self.n}  kappa={self.kappa_text}  agreement={self.accuracy:.1%} "
                f"(95% Wilson interval {lo:.1%}–{hi:.1%})\n  {self.note}")


def validate_agreement(judge_labels: list[str], human_labels: list[str]) -> AgreementResult:
    """Report kappa and a Wilson interval for raw agreement, not for kappa.

    The interval assumes independent validation items. No inference about
    equivalence to human-human agreement is made.
    """
    kappa = cohens_kappa(judge_labels, human_labels)
    n = len(judge_labels)
    accuracy = sum(a == b for a, b in zip(judge_labels, human_labels)) / n
    z = 1.959963984540054
    denominator = 1 + z*z/n
    center = (accuracy + z*z/(2*n)) / denominator
    radius = z * math.sqrt(accuracy*(1-accuracy)/n + z*z/(4*n*n)) / denominator
    return AgreementResult(n, kappa, accuracy, (max(0., center-radius), min(1., center+radius)))


def agreement_for_judgments(judgments, label_document: dict) -> AgreementResult | None:
    """Refuse legacy query-level labels and match only verifiable pair identities."""
    from bayengine.judge import response_pair_id
    if label_document.get("schema_version") != 2:
        return None
    labels = label_document.get("labels", {})
    judge, human, seen = [], [], set()
    for j in judgments:
        if j.response_a is None or j.response_b is None:
            continue
        identity = response_pair_id(j.query, j.response_a, j.response_b)
        if j.pair_id != identity or identity in seen:
            continue
        label = labels.get(identity)
        if label is not None and label not in ("A", "B"):
            raise ValueError("Human labels must be A, B, or null (unlabelled)")
        if j.winner is not None and label is not None:
            judge.append(j.winner)
            human.append(label)
            seen.add(identity)
    return validate_agreement(judge, human) if judge else None


def annotation_template(judgments) -> dict:
    """Export exact pairs without revealing judge votes to the annotator."""
    return {"schema_version": 2,
            "labels": {j.pair_id: None for j in judgments if j.pair_id},
            "items": [{"pair_id": j.pair_id, "query": j.query,
                       "response_a": j.response_a, "response_b": j.response_b}
                      for j in judgments if j.pair_id]}
