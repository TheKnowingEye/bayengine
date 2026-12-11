# bayengine evaluation report

> Probabilities describe preferences among retained, order-consistent judgments. They do not establish human preference or model quality on other tasks.

**A** (A) vs **B** (B) on `claude-haiku-4-5 vs gemini-3.1-flash-lite`, judged by `gemma-4-26b-a4b-it`.

## Result

| Metric | Value |
|---|---|
| Winner (leader) | B (B) |
| Query count at stop | 4 (rule first fired; early stop disabled, ran 12 queries) |
| Final P(A beats B) | 0.0352 |
| Final expected loss (picking leader) | 0.0048 |
| Stopping rule | expected_loss (threshold 0.05) |
| Alternative rule (probability) | would stop (metric 0.9648) |

## Judge bias diagnostics

| Check | Value |
|---|---|
| Position-swap disagreement rate | 41.7% (5/12 judgments flagged and excluded) |
| Mean response length A / B | 1513 / 2917 chars |
| Longer response win rate | 85.7% |
| A win rate, similar lengths | 0.0% |
| A win rate, different lengths | 33.3% |
| Controlled length coefficient (per-arm standardized) | -3.158 |

> Length-control note: positive: longer-than-usual-for-its-arm responses win more often even after controlling for each arm's typical verbosity; near zero: no detected linear association with relative length. This diagnostic does not identify or remove causal verbosity bias

## Method comparison — Bayesian vs anytime-valid (same judgments)

| | Bayesian (expected loss) | Anytime-valid (e-process) |
|---|---|---|
| Stopping point | n = 4 (threshold 0.05) | not reached (α = 0.05) |
| Final confidence | P(A beats B) = 0.0352, E[loss\|B] = 0.0048 | e-value = 2.29 vs threshold 20, 95% CS for P(A wins) = [0.008, 0.668] |
| Winner | B | undecided |

> Bayesian rule declares B (B); the anytime-valid rule has NOT rejected the null — no winner under the stricter time-uniform guarantee yet.

> Bayesian stopping uses a user-selected posterior risk threshold; the e-process's guarantee is time-uniform — its type-I error stays controlled no matter how often you peek or when you stop.

## Human-agreement validation (judge reliability)

_No human labels supplied for this run — validation skipped._

## Posterior trajectory

![posterior trajectory](final_report_models_trajectory.png)

Mean win rate of A with 95% credible interval after each consistent judgment; the interval narrowing toward the stop line is the number of queries it took to reach confidence.
