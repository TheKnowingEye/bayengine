"""Human-agreement validation (PRD §4).

Compares the LLM judge's labels against independent human labels on a
validation subset and asks: does the judge agree with a human about as much
as a second human would?

  * Cohen's Kappa between judge and human labels (chance-corrected).
  * z-score against an assumed human-human baseline kappa (default 0.75,
    a mid-point of the ~0.7-0.8 range typically cited for annotator
    agreement when no second human labeler is available).

Interpretation bands (PRD §4):
  |z| < 1  -> "human-like"        — judge agrees with humans about as much
                                    as another human would.
  z  > 1   -> "super-consistent"  — a FLAG TO INVESTIGATE, not automatically
                                    good: the judge may be taking shortcuts
                                    (e.g. always preferring longer answers)
                                    rather than agreeing for the right reasons.
  z  < -1  -> "below expected agreement" — investigate; judge may be unreliable.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

BASELINE_KAPPA = 0.75


def cohens_kappa(labels_1: list[str], labels_2: list[str]) -> float:
    """Cohen's Kappa between two raters' labels over the same items.

    kappa = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and
    p_e is the agreement expected by chance from each rater's marginals.

    Edge case: if p_e == 1 both raters use a single identical category for
    everything; agreement is trivially perfect but kappa is undefined
    (0/0). We return 1.0 for perfect agreement and 0.0 otherwise.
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
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


@dataclass(frozen=True)
class AgreementResult:
    n: int                    # validation items compared
    kappa: float              # judge-human Cohen's Kappa
    baseline_kappa: float     # assumed human-human baseline
    standard_error: float
    z_score: float
    band: str                 # 'human-like' | 'super-consistent' | 'below expected agreement'
    note: str                 # interpretation caveat for the report

    def render(self) -> str:
        return (
            f"n={self.n}  kappa={self.kappa:.3f}  "
            f"baseline={self.baseline_kappa:.2f}  SE={self.standard_error:.3f}  "
            f"z={self.z_score:+.2f}  ->  {self.band}\n  {self.note}"
        )


def validate_agreement(
    judge_labels: list[str],
    human_labels: list[str],
    baseline_kappa: float = BASELINE_KAPPA,
) -> AgreementResult:
    """Kappa + z-score normalized comparison against the human baseline.

    SE approximation (PRD §4): SE ~= sqrt((1 - baseline_kappa) / n).
    NOTE: this is a simple working approximation, not a rigorous derivation
    of the sampling variance of kappa — it treats the assumed baseline as
    having uncertainty that shrinks with the validation-set size.
    """
    kappa = cohens_kappa(judge_labels, human_labels)
    n = len(judge_labels)
    standard_error = math.sqrt((1.0 - baseline_kappa) / n)
    z = (kappa - baseline_kappa) / standard_error

    if z > 1.0:
        band = "super-consistent"
        note = ("FLAG TO INVESTIGATE — agreement above the human-human baseline is not "
                "automatically good: the judge may be taking shortcuts (e.g. always "
                "preferring longer or first-position answers) rather than genuinely "
                "agreeing with human judgment for the right reasons.")
    elif z < -1.0:
        band = "below expected agreement"
        note = ("INVESTIGATE — the judge agrees with the human less than a second human "
                "would be expected to; the judge may be unreliable for this task.")
    else:
        band = "human-like"
        note = ("The judge falls within the range of agreement expected between two "
                "human labelers.")
    return AgreementResult(
        n=n, kappa=kappa, baseline_kappa=baseline_kappa,
        standard_error=standard_error, z_score=z, band=band, note=note,
    )
