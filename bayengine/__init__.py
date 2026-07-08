"""bayengine — Statistical LLM Evaluation Engine.

Runs two prompt configurations head-to-head on a query set, scores each
pair with an LLM-as-judge (position-swap corrected), and uses Bayesian
sequential testing (Beta-Binomial) to declare a winner with early stopping.

v1 scope: two prompts, same underlying model.
"""

from bayengine.bayes import BetaBinomialEngine, StopMode, TrajectoryPoint
from bayengine.harness import PromptConfig, PairedResponse, TestHarness
from bayengine.judge import PairwiseJudge, PairJudgment, SelfPreferenceError
from bayengine.runner import SequentialEvaluation, EvalReport

__all__ = [
    "BetaBinomialEngine",
    "StopMode",
    "TrajectoryPoint",
    "PromptConfig",
    "PairedResponse",
    "TestHarness",
    "PairwiseJudge",
    "PairJudgment",
    "SelfPreferenceError",
    "SequentialEvaluation",
    "EvalReport",
]
