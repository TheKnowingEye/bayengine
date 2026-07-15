# bayengine evaluation report

## ⚠️ WARNING — judge failed its reliability check

> **The LLM judge (`gemma-4-26b-a4b-it`) agrees with human labels less than a second human would be expected to** (Cohen's Kappa = -0.312, z = -5.62 against the 0.75 human-human baseline, n = 7). **Treat the win probability below with caution** — it measures this judge's preferences, which this check indicates may not track human judgment for this task.

**reasoning-first** (A) vs **direct-answer** (B) on `claude-haiku-4-5`, judged by `gemma-4-26b-a4b-it`.

## Result

| Metric | Value |
|---|---|
| Winner (leader) | A (reasoning-first) |
| Query count at stop | 3 (rule first fired; early stop disabled, ran 12 queries) |
| Final P(A beats B) | 0.9984 |
| Expected loss at stop (picking leader) | 0.0001 |
| Stopping rule | expected_loss (threshold 0.05) |
| Alternative rule (probability) | would stop (metric 0.9983) |

## Judge bias diagnostics

| Check | Value |
|---|---|
| Position-bias disagreement rate | 33.3% (4/12 judgments flagged and excluded) |
| Mean response length A / B | 2111 / 1558 chars |
| Longer response win rate | 75.0% |
| A win rate, similar lengths | 80.0% |
| A win rate, different lengths | 100.0% |
| Controlled length coefficient (per-arm standardized) | +1.842 |

> Length-control note: positive: longer-than-usual-for-its-arm responses win more often even after controlling for each arm's typical verbosity; near zero: the raw length-win correlation is explained by per-arm style, not verbosity bias

## Method comparison — Bayesian vs anytime-valid (same judgments)

| | Bayesian (expected loss) | Anytime-valid (e-process) |
|---|---|---|
| Stopping point | n = 3 (threshold 0.05) | not reached (α = 0.05) |
| Final confidence | P(A beats B) = 0.9984, E[loss\|A] = 0.0001 | e-value = 3.56 vs threshold 20, 95% CS for P(A wins) = [0.439, 0.999] |
| Winner | A | undecided |

> Bayesian rule declares A (reasoning-first); the anytime-valid rule has NOT rejected the null — no winner under the stricter time-uniform guarantee yet.

> The Bayesian rule optimizes for fewer queries; the e-process's guarantee is time-uniform — its type-I error stays controlled no matter how often you peek or when you stop.

## Human-agreement validation (judge reliability)

| Metric | Value |
|---|---|
| Validation items | 7 |
| Judge-human Cohen's Kappa | -0.312 |
| Assumed human-human baseline | 0.75 |
| Standard error (approx.) | 0.189 |
| z-score | -5.62 |
| Verdict | **below expected agreement** |

> INVESTIGATE — the judge agrees with the human less than a second human would be expected to; the judge may be unreliable for this task.

## Posterior trajectory

![posterior trajectory](final_report_dual_trajectory.png)

Mean win rate of A with 95% credible interval after each consistent judgment; the interval narrowing toward the stop line is the number of queries it took to reach confidence.
