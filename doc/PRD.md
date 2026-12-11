> Historical design notes. The README and executable regression tests supersede the independent-arm posterior comparison, heuristic kappa z-test, and bias-correction claims in this document.

# Build: Statistical LLM Evaluation Engine

## What this is
A portfolio project: a CLI/library tool that runs two LLM configurations head-to-head on a set of test queries, scores each response with an LLM-as-judge, and uses Bayesian sequential testing to declare a statistically confident winner — stopping early once confidence is high enough, rather than always running a fixed sample size. It explicitly measures and corrects for known LLM-judge biases and validates judge reliability against human labels, rather than trusting the judge blindly.

## Scope for v1 (build this first, nothing else)
Comparison type: **two prompts, same underlying model.** This is the cleanest case — differences in output are attributable to the prompt, not to confounding model-level style/verbosity defaults. Do not build model-vs-model or RAG-vs-RAG comparison in v1; leave clean extension points but don't implement them.

## Core components

### 1. Test harness
- Takes: two prompt configurations (A/B), a set of test queries, a target model to run them against.
- Runs each query through both configurations, collects paired responses.

### 2. LLM-as-judge scoring
- A separate judge model (not the same model/family as the one being tested, to avoid self-preference bias contaminating the comparison).
- Pairwise comparison judging (not independent scoring) — ask the judge "which response is better, A or B" per query, matching the MT-Bench/Chatbot Arena methodology.
- **Position bias correction**: run every pairwise judgment twice with A/B order swapped, and either discard/flag disagreements or average them. This is the standard, cheap mitigation — implement it as a mandatory step, not optional.
- **Verbosity/length bias correction**: log response length alongside each judgment; report a length-controlled analysis (e.g., regress judge outcome against length difference, or bucket comparisons by length-parity and report those separately) so a user can see whether the winner is winning on substance or on being longer.
- **Self-preference bias mitigation**: enforced structurally by requiring judge model ≠ configuration model family (see above), not just by a paper's proxy metric.

### 3. Bayesian sequential testing engine
- Each pairwise judgment is a Bernoulli trial (did A beat B?). Model win-rate with a **Beta-Binomial conjugate model** — Beta(1,1) prior updated after each judged query. Do not use PyMC/NumPyro/MCMC — this has a closed-form posterior; use `scipy.stats.beta` directly.
- After each new judgment, update both posteriors and compute:
  - **Probability A beats B** (Monte Carlo: sample both posteriors, compare draws — cheap, don't need exact integral).
  - **Expected loss of stopping now and picking the current leader** — this is the primary stopping rule, not just a probability threshold. Stop when expected loss falls below a configurable threshold (e.g., expected loss < 0.01 in win-rate terms), and expose the threshold as a parameter.
- Support both: a simpler "probability to beat control > X%" mode and the expected-loss mode, and let the report show both so the write-up can compare them.
- Log the full posterior trajectory (mean, credible interval, expected loss) after every query so you can visualize "how many queries did it take to reach confidence" — this is your headline result.
- Reference implementations to look at (don't blindly copy, but check your logic against): `bayesAB` (GitHub, FrankPortman) for Monte Carlo posterior comparison patterns, and the "Risk" metric concept (expected loss as the stopping decision) from Bayesian A/B testing writeups.

### 4. Human-agreement validation
- Take a small subset of the judged queries (e.g., 30-50) and have a human (you) independently label the winner.
- Compute Cohen's Kappa between judge and human labels.
- Don't just report a raw kappa against a fixed "good enough" threshold — implement the **z-score normalized comparison**: compare your judge-human kappa against an expected human-human baseline kappa (cite ~0.7-0.8 range as a reasonable assumed baseline if you don't have a second human labeler) and report whether the judge falls in a "human-like" range (|z| < 1) or a "super-consistent" range (z > 1). Explicitly note in the output that super-consistent agreement is a *flag to investigate*, not automatically good — it can indicate the judge is taking shortcuts (e.g., always preferring longer/first-position answers) rather than genuinely agreeing with human judgment for the right reasons.
- **z-score calculation**: treat the assumed human-human baseline kappa (0.75) as having its own standard error — for a validation set of size n, approximate `SE ≈ sqrt((1 - baseline_kappa) / n)` as a simple working approximation (note in code comments that this is a simplification, not a rigorous derivation), then compute `z = (observed_kappa - baseline_kappa) / SE`. Flag |z| < 1 as "human-like," z > 1 as "super-consistent" (investigate), z < -1 as "below expected agreement" (investigate — judge may be unreliable).