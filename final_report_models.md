# bayengine evaluation report

**claude-haiku-4-5** (A) vs **gemini-3.1-flash-lite** (B) on `claude-haiku-4-5 vs gemini-3.1-flash-lite`, judged by `gemma-4-26b-a4b-it`.

## Result

| Metric | Value |
|---|---|
| Winner (leader) | B (gemini-3.1-flash-lite) |
| Query count at stop | 3 (rule first fired; early stop disabled, ran 12 queries) |
| Final P(A beats B) | 0.0052 |
| Expected loss at stop (picking leader) | 0.0004 |
| Stopping rule | expected_loss (threshold 0.05) |
| Alternative rule (probability) | would stop (metric 0.9949) |

## Judge bias diagnostics

| Check | Value |
|---|---|
| Position-bias disagreement rate | 41.7% (5/12 judgments flagged and excluded) |
| Mean response length A / B | 1513 / 2917 chars |
| Longer response win rate | 85.7% |
| A win rate, similar lengths | 0.0% |
| A win rate, different lengths | 33.3% |
| Controlled length coefficient (per-arm standardized) | -3.158 |

> Length-control note: positive: longer-than-usual-for-its-arm responses win more often even after controlling for each arm's typical verbosity; near zero: the raw length-win correlation is explained by per-arm style, not verbosity bias

## Human-agreement validation (judge reliability)

_No human labels supplied for this run — validation skipped._

## Posterior trajectory

![posterior trajectory](final_report_models_trajectory.png)

Mean win rate of A with 95% credible interval after each consistent judgment; the interval narrowing toward the stop line is the number of queries it took to reach confidence.
