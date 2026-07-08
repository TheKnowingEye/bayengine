# bayengine evaluation report

## ⚠️ WARNING — judge failed its reliability check

> **The LLM judge (`gemma-4-26b-a4b-it`) agrees with human labels less than a second human would be expected to** (Cohen's Kappa = 0.054, z = -3.68 against the 0.75 human-human baseline, n = 7). **Treat the win probability below with caution** — it measures this judge's preferences, which this check indicates may not track human judgment for this task.

**reasoning-first** (A) vs **direct-answer** (B) on `claude-haiku-4-5`, judged by `gemma-4-26b-a4b-it`.

## Result

| Metric | Value |
|---|---|
| Winner (leader) | A (reasoning-first) |
| Query count at stop | 3 |
| Final P(A beats B) | 0.9800 |
| Expected loss at stop (picking leader) | 0.0014 |
| Stopping rule | expected_loss (threshold 0.05) |
| Alternative rule (probability) | would stop (metric 0.9800) |

## Judge bias diagnostics

| Check | Value |
|---|---|
| Position-bias disagreement rate | 8.3% (1/12 judgments flagged and excluded) |
| Mean response length A / B | 2070 / 1655 chars |
| Longer response win rate | 63.6% |
| A win rate, similar lengths | 50.0% |
| A win rate, different lengths | 100.0% |

## Human-agreement validation (judge reliability)

| Metric | Value |
|---|---|
| Validation items | 7 |
| Judge-human Cohen's Kappa | 0.054 |
| Assumed human-human baseline | 0.75 |
| Standard error (approx.) | 0.189 |
| z-score | -3.68 |
| Verdict | **below expected agreement** |

> INVESTIGATE — the judge agrees with the human less than a second human would be expected to; the judge may be unreliable for this task.

## Posterior trajectory

![posterior trajectory](final_report_trajectory.png)

Mean win rate of A with 95% credible interval after each consistent judgment; the interval narrowing toward the stop line is the number of queries it took to reach confidence.
