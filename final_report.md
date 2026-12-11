# bayengine evaluation report

> Probabilities describe preferences among retained, order-consistent judgments. They do not establish human preference or model quality on other tasks.

**A** (A) vs **B** (B) on `claude-haiku-4-5`, judged by `gemma-4-26b-a4b-it`.

## Result

| Metric | Value |
|---|---|
| Winner (leader) | A (A) |
| Query count at stop | 8 (rule first fired; early stop disabled, ran 12 queries) |
| Final P(A beats B) | 0.9270 |
| Final expected loss (picking leader) | 0.0091 |
| Stopping rule | expected_loss (threshold 0.05) |
| Alternative rule (probability) | would not stop (metric 0.9270) |

## Judge bias diagnostics

| Check | Value |
|---|---|
| Position-swap disagreement rate | 8.3% (1/12 judgments flagged and excluded) |
| Mean response length A / B | 2070 / 1655 chars |
| Longer response win rate | 63.6% |
| A win rate, similar lengths | 50.0% |
| A win rate, different lengths | 100.0% |
| Controlled length coefficient (per-arm standardized) | +1.597 |

> Length-control note: positive: longer-than-usual-for-its-arm responses win more often even after controlling for each arm's typical verbosity; near zero: no detected linear association with relative length. This diagnostic does not identify or remove causal verbosity bias

## Method comparison — Bayesian vs anytime-valid (same judgments)

| | Bayesian (expected loss) | Anytime-valid (e-process) |
|---|---|---|
| Stopping point | n = 8 (threshold 0.05) | not reached (α = 0.05) |
| Final confidence | P(A beats B) = 0.9270, E[loss\|A] = 0.0091 | e-value = 1.03 vs threshold 20, 95% CS for P(A wins) = [0.305, 0.899] |
| Winner | A | undecided |

> Bayesian rule declares A (A); the anytime-valid rule has NOT rejected the null — no winner under the stricter time-uniform guarantee yet.

> Bayesian stopping uses a user-selected posterior risk threshold; the e-process's guarantee is time-uniform — its type-I error stays controlled no matter how often you peek or when you stop.

## Human-agreement validation (judge reliability)

_No human labels supplied for this run — validation skipped._

## Posterior trajectory

![posterior trajectory](final_report_trajectory.png)

Mean win rate of A with 95% credible interval after each consistent judgment; the interval narrowing toward the stop line is the number of queries it took to reach confidence.
