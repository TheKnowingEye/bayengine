# bayengine — Statistical LLM Evaluation Engine

**Which of two prompts is actually better?** Most LLM eval setups answer this by running a fixed batch of queries through an LLM judge and counting wins — trusting the judge blindly and paying for every query whether the answer is already obvious or not. bayengine runs the comparison as a **Bayesian sequential test**: it reaches statistical confidence with fewer queries than fixed-sample evaluation, **corrects for known LLM-judge biases explicitly** (position bias, verbosity bias, self-preference), and **validates the judge itself against human labels** — so when the judge is unreliable, the system says so instead of shipping a confident wrong answer.

## How it works

```mermaid
flowchart LR
    Q[Query set] --> H[Test harness<br/>two prompts, one model]
    H -->|paired responses| J[LLM judge<br/>different model family]
    J -->|"judged twice, A/B order swapped<br/>disagreements flagged & excluded<br/>lengths logged"| E[Bayesian engine<br/>Beta-Binomial posterior]
    E -->|"expected-loss stopping rule:<br/>halt when confident"| E
    J -.->|judge labels| V["Human-agreement validation<br/>Cohen's κ + z-score"]
    E --> R[Report + dashboard]
    V -->|"reliability verdict<br/>(warning banner on failure)"| R
```

- **Harness** — runs each query through both prompt configs against one target model, lazily, so early stopping saves real API calls.
- **Judge** — a model from a *different family* than the one under test (structural self-preference mitigation, enforced in code). Every pair is judged **twice with presentation order swapped**; if the verdicts disagree, that judgment is position-biased noise and gets excluded. Response lengths are logged for a verbosity-bias breakdown.
- **Engine** — each consistent verdict is a Bernoulli trial updating a closed-form Beta(1,1) posterior (`scipy.stats.beta`, no MCMC). After every trial it computes P(A beats B) by Monte Carlo and the **expected loss of stopping now** — the primary stopping rule — and halts once that risk drops below threshold.
- **Validation** — the judge's verdicts are scored against human labels with Cohen's κ, z-normalized against a 0.75 human-human baseline. Verdicts: *human-like*, *super-consistent* (investigate — the judge may be taking shortcuts), or *below expected agreement* (investigate — the judge may be unreliable).

## What the real run showed

One live experiment (Claude Haiku 4.5 answering, `reasoning-first` vs `direct-answer` prompts, Gemma 4 judging) produced both of the failure modes this project exists to catch:

### 1. The early-stopping reversal

A won the first 3 trials. The expected-loss stopping rule fired right there — at n=3, risk 0.0013, comfortably under threshold. Had the run stopped, "A wins" would have shipped on three data points. But the run continued (early stop disabled for validation coverage), and **the posterior collapsed back to a coin flip by trial 6** before A genuinely pulled ahead to win 8–3 (final P(A beats B) = 0.98):

![Posterior trajectory: mean win rate of A with 95% credible interval, stop rule firing at n=3, dipping to 0.5 by n=6, recovering to 0.69 by n=11](final_report_trajectory.png)

Same conclusion, but the wobble in the middle is the honest picture of how much evidence three unanimous verdicts really are — and a concrete argument for tighter stopping thresholds than the one this demo used.

### 2. The judge that failed its own reliability check

The judge that produced that 8–3 result agreed with independent human labels at **κ = 0.054** — barely above chance. The system flagged it automatically, at the top of the generated report:

> ## ⚠️ WARNING — judge failed its reliability check
>
> **The LLM judge (`gemma-4-26b-a4b-it`) agrees with human labels less than a second human would be expected to** (Cohen's Kappa = 0.054, z = −3.68 against the 0.75 human-human baseline, n = 7). **Treat the win probability below with caution** — it measures this judge's preferences, which this check indicates may not track human judgment for this task.

A second judge (Gemini 2.5 Flash) preferred the *opposite* prompt on the same pair in a separate run. That disagreement is exactly why a win probability without a judge-reliability check is a number you shouldn't trust.

## Quickstart

```bash
pip install anthropic scipy numpy matplotlib streamlit pytest
```

Put API keys in a `.env` file at the repo root (gitignored):

```
ANTHROPIC_API_KEY=sk-ant-...   # target model (Claude)
GEMINI_API_KEY=...             # judge model (non-Claude family — enforced)
```

Run an evaluation:

```bash
# Sequential run with early stopping
python run_eval.py --pair reasoning-vs-direct --judge-model gemma-4-26b-a4b-it

# Judge every query (needed for full human-agreement validation coverage)
python run_eval.py --pair reasoning-vs-direct --judge-model gemma-4-26b-a4b-it --no-early-stop
```

Outputs: `final_report.md` + trajectory PNG, raw judgments/trajectory JSON. Then:

```bash
streamlit run dashboard.py           # interactive dashboard (see below)
python -m bayengine.report           # regenerate the report from a raw JSON dump
python run_eval.py --dry-run --queries queries.json   # estimate calls & cost, no API usage
python -m pytest tests/              # 49 tests: posterior math, stopping rules, kappa/z, report, dashboard
```

The dashboard has two tabs: **Saved run** (explore an existing run — plain-language verdict, Plotly trajectory with a stopping-mode toggle, bias diagnostics) and **New evaluation** (enter two prompts, upload queries or use the sample set, and run the full pipeline from the browser with live progress). No API keys handy? `BAYENGINE_FAKE_LLM=1 streamlit run dashboard.py` runs the pipeline offline with deterministic fake clients — the same ones the test suite uses.

Prompt pairs live in `configs.json`, queries in `queries.json`, human labels in `human_labels.json`.

## Scope (v1)

**Does:** two prompts, same underlying model — the cleanest comparison, where output differences are attributable to the prompt rather than model-level style defaults. Pairwise judging (MT-Bench/Chatbot Arena style), mandatory position-swap correction, verbosity-bias reporting, structural self-preference enforcement, sequential early stopping, human-agreement validation.

**Doesn't:** model-vs-model or RAG-vs-RAG comparison (clean extension points exist — the harness takes any config type — but v1 deliberately doesn't implement them). The stopping rule is **Bayesian, not anytime-valid**: expected loss under a Beta posterior controls *Bayesian* risk, not frequentist type-I error under continuous peeking — the n=3 reversal above is that caveat made visible. Bayesian was chosen anyway because the paired-Bernoulli setup has an exact closed-form conjugate posterior (cheap, no MCMC), "expected loss in win-rate terms" is a threshold a practitioner can actually reason about, and early stopping falls out of the framework naturally rather than being bolted on.

## Tech stack

| Layer | Choice |
|---|---|
| Posterior math | `scipy.stats.beta` (closed-form conjugate updates) + NumPy Monte Carlo |
| Target model | Claude (Anthropic SDK) |
| Judge model | Gemini / Gemma via Google's OpenAI-compatible endpoint (stdlib HTTP, retry + rate-limit pacing) |
| Report | Markdown + matplotlib trajectory plot |
| Dashboard | Streamlit + Plotly (viewer + in-browser evaluation runner; verified headlessly with Streamlit's AppTest framework) |
| Tests | pytest — 49 tests covering posterior updates against known sequences, stopping-rule behavior, judge bias handling, κ/z math, report generation, dry-run cost estimation, and the dashboard's full click-to-report flow |
