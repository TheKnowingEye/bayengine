"""CLI entry point: real end-to-end evaluation run.

Compares two system prompts on one target model, judged by a model from a
different family (enforced), with Bayesian sequential early stopping.

Credentials (env vars):
  ANTHROPIC_API_KEY                     -> target model (Claude)
  OPENAI_API_KEY / OPENROUTER_API_KEY /
  GEMINI_API_KEY                        -> judge model (non-Claude family)

With only OPENROUTER_API_KEY set, both target and judge run through
OpenRouter (target stays a Claude model; judge stays non-Claude, so the
family constraint holds).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from pathlib import Path

from bayengine.anytime import AnytimeEngine
from bayengine.bayes import BetaBinomialEngine, StopMode
from bayengine.harness import ArmConfig, PromptConfig, TestHarness
from bayengine.llm import model_family
from bayengine.judge import PairwiseJudge
from bayengine.llm import AnthropicClient, OpenAICompatClient
from bayengine.report import write_final_report
from bayengine.runner import SequentialEvaluation
from bayengine.validation import validate_agreement

def load_prompt_pair(path: str, pair_name: str) -> tuple[PromptConfig, PromptConfig]:
    with open(path, encoding="utf-8") as fh:
        pairs = json.load(fh)
    if pair_name not in pairs:
        sys.exit(f"Unknown pair {pair_name!r}; available: {', '.join(pairs)}")
    pair = pairs[pair_name]
    return (
        PromptConfig(pair["a"]["name"], pair["a"]["system_prompt"]),
        PromptConfig(pair["b"]["name"], pair["b"]["system_prompt"]),
    )

_DEFAULT_JUDGE_BY_PROVIDER = {
    "OPENAI_API_KEY": "gpt-5.1",
    "OPENROUTER_API_KEY": "openai/gpt-5.1",
    "GEMINI_API_KEY": "gemini-2.5-flash",
}


def load_dotenv(path: str = ".env") -> None:
    """Load KEY=value lines from a .env file into os.environ (no override)."""
    env_file = Path(path)
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if value and key not in os.environ:
            os.environ[key] = value


def client_for_model(model: str):
    """Route a model id to a client based on its family and available keys."""
    family = model_family(model)
    if family == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit(f"{model} needs ANTHROPIC_API_KEY")
        return AnthropicClient()
    if family in ("gemini", "gemma"):
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            sys.exit(f"{model} needs GEMINI_API_KEY")
        return OpenAICompatClient(key, "gemini", min_interval=6.5)
    if family == "gpt":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            sys.exit(f"{model} needs OPENAI_API_KEY")
        return OpenAICompatClient(key, "openai")
    sys.exit(f"no client route for model family {family!r} ({model})")


def build_clients(args):
    """Resolve target and judge clients from available credentials."""
    judge_client = OpenAICompatClient.from_env()
    judge_model = args.judge_model
    if judge_model is None:
        for env, default in _DEFAULT_JUDGE_BY_PROVIDER.items():
            if os.environ.get(env):
                judge_model = default
                break

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    if anthropic_key:
        target_client = AnthropicClient()
        target_model = args.target_model
    elif openrouter_key:
        # Route the Claude target through OpenRouter too.
        target_client = OpenAICompatClient(openrouter_key, "openrouter")
        target_model = args.target_model
        if not target_model.startswith("anthropic/"):
            target_model = f"anthropic/{target_model}"
    else:
        sys.exit(
            "No credentials for the target model. Set ANTHROPIC_API_KEY "
            "(or OPENROUTER_API_KEY to route everything through OpenRouter)."
        )

    if judge_client is None or judge_model is None:
        sys.exit(
            "No credentials for a non-Claude judge. Set one of OPENAI_API_KEY, "
            "OPENROUTER_API_KEY, or GEMINI_API_KEY."
        )
    return target_client, target_model, judge_client, judge_model


def main() -> None:
    parser = argparse.ArgumentParser(description="bayengine end-to-end evaluation run")
    parser.add_argument("--target-model", default="claude-haiku-4-5")
    parser.add_argument("--judge-model", default=None,
                        help="defaults per judge provider (must be non-Claude)")
    parser.add_argument("--queries", default="queries.json")
    parser.add_argument("--configs", default="configs.json",
                        help="JSON file of named prompt pairs")
    parser.add_argument("--pair", default="helpful-vs-terse",
                        help="which prompt pair from --configs to evaluate")
    parser.add_argument("--max-queries", type=int, default=12)
    parser.add_argument("--mode", choices=[m.value for m in StopMode],
                        default=StopMode.EXPECTED_LOSS.value)
    parser.add_argument("--loss-threshold", type=float, default=0.05,
                        help="expected-loss stopping threshold (win-rate terms)")
    parser.add_argument("--prob-threshold", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="significance level for the anytime-valid e-process "
                             "run alongside the Bayesian engine")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--out", default="eval_report.json",
                        help="where to dump the raw trajectory/judgments as JSON")
    parser.add_argument("--human-labels", default="human_labels.json",
                        help="JSON of manually-labeled winners per pair (PRD §4)")
    parser.add_argument("--no-early-stop", action="store_true",
                        help="judge every query even after confidence is reached "
                             "(needed for a full human-agreement validation subset)")
    parser.add_argument("--final-report", default="final_report.md",
                        help="markdown report path (trajectory plot saved alongside)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print estimated API call count and cost, then exit "
                             "without making any API calls")
    parser.add_argument("--cost-per-call", type=float, default=0.001,
                        help="rough cost per judge call in USD for --dry-run "
                             "estimates (default $0.001, flash-tier ballpark)")
    parser.add_argument("--model-a", default=None,
                        help="model-vs-model mode (PRD v2 §1): arm A model id; "
                             "requires --model-b, ignores --pair")
    parser.add_argument("--model-b", default=None,
                        help="model-vs-model mode: arm B model id")
    parser.add_argument("--shared-prompt",
                        default="You are a helpful assistant. Answer the user's "
                                "question accurately, clearly, and completely.",
                        help="system prompt applied to BOTH arms in model-vs-model "
                             "mode, so output differences are attributable to the model")
    args = parser.parse_args()

    load_dotenv()
    with open(args.queries, encoding="utf-8") as fh:
        queries = json.load(fh)[: args.max_queries]
    prompt_a, prompt_b = load_prompt_pair(args.configs, args.pair)

    if args.dry_run:
        # Estimate and exit BEFORE building any client — no network activity.
        n = len(queries)
        target_calls = n * 2          # each query answered by both configs
        judge_calls = n * 2           # each pair judged twice (position swap)
        judge_cost = judge_calls * args.cost_per_call
        total_cost = (target_calls + judge_calls) * args.cost_per_call
        print("DRY RUN — no API calls will be made")
        print(f"  queries:                {n}")
        print(f"  target model calls:     {target_calls}  ({n} queries x 2 configs)")
        print(f"  judge calls:            {judge_calls}  ({n} queries x 2 for position swap)")
        print(f"  estimated call count:   {target_calls + judge_calls} total")
        print(f"  estimated judge cost:   ${judge_cost:.4f}  "
              f"(at ${args.cost_per_call}/call)")
        print(f"  estimated total cost:   ${total_cost:.4f}  "
              f"(if target calls cost the same per call)")
        print(f"  note: with early stopping (mode={args.mode}, "
              f"threshold={args.loss_threshold if args.mode == 'expected_loss' else args.prob_threshold}) "
              "the run may stop sooner and cost less; this is the ceiling.")
        return

    if args.model_a and args.model_b:
        # Model-vs-model mode (PRD v2 §1): same prompt, two models. Each arm
        # carries its own model + client; the judge must differ from BOTH
        # arm families (enforced by PairwiseJudge).
        client_a = client_for_model(args.model_a)
        client_b = client_for_model(args.model_b)
        prompt_a = ArmConfig(args.model_a, args.shared_prompt,
                             model=args.model_a, client=client_a)
        prompt_b = ArmConfig(args.model_b, args.shared_prompt,
                             model=args.model_b, client=client_b)
        judge_client = OpenAICompatClient.from_env()
        judge_model = args.judge_model
        if judge_model is None:
            for env, default in _DEFAULT_JUDGE_BY_PROVIDER.items():
                if os.environ.get(env):
                    judge_model = default
                    break
        if judge_client is None or judge_model is None:
            sys.exit("No judge credentials — set OPENAI_API_KEY, OPENROUTER_API_KEY, "
                     "or GEMINI_API_KEY (judge family must differ from both arms).")
        target_model = f"{args.model_a} vs {args.model_b}"
        harness = TestHarness(client_a, target_model, max_tokens=args.max_tokens)
        judge = PairwiseJudge(judge_client, judge_model, [args.model_a, args.model_b])
    else:
        target_client, target_model, judge_client, judge_model = build_clients(args)
        harness = TestHarness(target_client, target_model, max_tokens=args.max_tokens)
        judge = PairwiseJudge(judge_client, judge_model, target_model)  # enforces family split
    engine = BetaBinomialEngine()
    evaluation = SequentialEvaluation(
        harness, judge, engine,
        stop_mode=StopMode(args.mode),
        loss_threshold=args.loss_threshold,
        prob_threshold=args.prob_threshold,
        early_stop=not args.no_early_stop,
        anytime_engine=AnytimeEngine(alpha=args.alpha),
    )

    print(f"target={target_model}  judge={judge_model}  pair={args.pair}  "
          f"queries={len(queries)}  mode={args.mode}\n")
    report = evaluation.run(queries, prompt_a, prompt_b)
    print()
    print(report.render())

    # Human-agreement validation (PRD §4): compare judge labels against the
    # manually-labeled subset on queries both have verdicts for. Labels are
    # keyed to PROMPT pairs — in model-vs-model mode they describe a
    # different comparison entirely, so validation is skipped there.
    agreement = None
    labels_file = Path(args.human_labels)
    if args.model_a and args.model_b:
        print("\nHuman-agreement validation skipped: existing labels are for "
              "prompt pairs, not this model-vs-model comparison.")
    elif labels_file.exists():
        all_labels = json.loads(labels_file.read_text(encoding="utf-8"))
        pair_labels: dict = all_labels.get(args.pair, {})
        judge_labels, human_labels = [], []
        for j in report.judgments:
            if j.winner is not None and j.query in pair_labels:
                judge_labels.append(j.winner)
                human_labels.append(pair_labels[j.query])
        if judge_labels:
            agreement = validate_agreement(judge_labels, human_labels)
            print("\nHuman-agreement validation (PRD §4):")
            print(f"  {agreement.render()}")
        else:
            print(f"\nNo overlap between judged queries and human labels for pair "
                  f"{args.pair!r} — validation skipped.")

    plot_path = str(Path(args.final_report).with_suffix("")) + "_trajectory.png"
    write_final_report(report, agreement, args.final_report, plot_path)
    print(f"final report written to {args.final_report} (plot: {plot_path})")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "target_model": report.target_model,
                "judge_model": report.judge_model,
                "disagreement_rate": report.disagreement_rate,
                "final_prob_a_beats_b": report.final_prob_a_beats_b,
                "final_expected_loss_leader": report.final_expected_loss_leader,
                "leader": report.leader,
                "stopped_early": report.stopped_early,
                "stop_at_n": report.stop_at_n,
                "judgments": [vars(j) for j in report.judgments],
                "trajectory": [
                    {**vars(p), "ci95_a": list(p.ci95_a), "ci95_b": list(p.ci95_b)}
                    for p in report.trajectory
                ],
                "anytime": None if report.anytime is None else {
                    **vars(report.anytime),
                    "trajectory": [vars(p) for p in report.anytime_trajectory],
                },
            },
            fh, indent=2,
        )
    print(f"\nraw data written to {args.out}")


if __name__ == "__main__":
    main()
