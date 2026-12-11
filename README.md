# BayEngine

An experimental Python framework for sequential, pairwise LLM evaluation.
It compares prompts or models, tracks a Bayesian posterior over retained
judge preferences, and can run an anytime-valid e-process alongside it.

## Statistical model

Each order-consistent comparison is one Bernoulli outcome. With a Beta(a,b)
prior, the posterior for p = P(A wins) is Beta(a + A wins, b + B wins).
B's probability is exactly 1-p. Posterior superiority is P(p > 0.5), and
expected regret is E[max(1-2p,0)] for choosing A (the reverse for B).
Both metrics are computed analytically with incomplete beta functions.
Stopping uses a configurable expected-regret or posterior-probability threshold.
These Bayesian thresholds are not frequentist error guarantees.

The optional uniform-mixture e-process tests p=0.5 and inverts into a
confidence sequence. Its time-uniform guarantees require the retained
outcome stream to satisfy the Bernoulli null assumptions. Filtering
order-inconsistent votes changes the population being evaluated.

## Judge checks and limitations

- Each pair is judged in both presentation orders. Only agreeing, parseable
  votes update the engines. Disagreement may reflect stochastic variability
  as well as order effects. There is no tie category.
- A family check prevents a judge from sharing a model family with either
  arm. This mitigates one concern and does not guarantee unbiased judging.
- Length buckets and a ridge-logistic coefficient describe associations
  with response length. They neither establish causal bias nor adjust the posterior.
- Exact-pair human labels support descriptive Cohen's kappa and raw
  agreement with a 95% Wilson interval (assuming independent items).
  Constant identical labels have undefined kappa. There is no assumed
  human-human baseline, heuristic z-test, or human-level certification.
- The bundled 12-query examples are small demonstrations. They do not
  establish general model quality or measured cost savings over fixed-sample testing.

## Run

```bash
pip install -r requirements.txt
python -m pytest tests -q
python run_eval.py --dry-run
python run_eval.py --pair reasoning-vs-direct --judge-model gemma-4-26b-a4b-it --no-early-stop
streamlit run dashboard.py
```

Real runs need ANTHROPIC_API_KEY (or OPENROUTER_API_KEY for the target)
and a compatible judge key in the environment or a gitignored .env file.
Do not commit credentials. Model identifiers and availability depend on the provider.
For an offline dashboard set BAYENGINE_FAKE_LLM=1 before starting Streamlit.
The test suite uses offline clients and includes dashboard interaction tests,
closed-form posterior regressions, numerical quadrature checks, and seeded
simulations of e-process error control and confidence-sequence coverage.

## Human annotations

Every new CLI run writes raw responses, ordered SHA-256 pair identities,
run settings, and an `<output>.annotations.json` template. Annotators review
the template's exact response pairs and fill its `labels` map with A or B.
The template omits judge votes. Do not change the paired response texts or
arm order after labelling. Pass the completed file with `--human-labels`
when regenerating a report:

```bash
python -m bayengine.report eval_report.json --human-labels eval_report.annotations.json --out reviewed.md
```

Legacy query-only labels cannot verify which generated responses were
labelled and are preserved in human_labels_legacy.json for provenance only.
They are excluded from validation. New labels must be supplied by a human;
the software does not manufacture annotations.

## Re-analysis of archived experiments

```bash
python -m bayengine.report eval_full.json --out final_report.md
```

The loader recomputes all statistical metrics from archived verdicts,
including historical files with obsolete posterior values. This makes no API
calls and cannot recover comparisons never collected. Historical files
without settings use CLI defaults (minimum 3 retained trials, loss 0.05,
probability 0.95, alpha 0.05). The included regenerated reports use those
settings and skip human validation because exact response texts were not archived.

The archived 8-3 result has P(p > 0.5) = **0.9270**, rather than the old
independent-arm calculation of about 0.98. Three consecutive A wins give
0.9375 and expected regret 0.0125. The corrected expected-loss threshold
0.01 therefore does not stop after those three wins. Threshold 0.05 may
still permit early stopping: selecting a loss threshold is a substantive
user decision, not a universal definition of sufficient evidence.

The code and examples are a research prototype. A representative held-out
query set, more exact-pair human labels and repeated trials are needed before
making deployment or sample-efficiency claims.
