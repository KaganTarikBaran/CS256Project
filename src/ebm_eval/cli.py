import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .config import (
    DEFAULT_DOMAIN,
    DEFAULT_LITELLM_PREFIX,
    DEFAULT_MAX_ERRORS,
    DEFAULT_MAX_K,
    DEFAULT_NUM_TASKS,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_PROPOSED_USER_SIMULATOR,
    DEFAULT_STANDARD_K,
    DEFAULT_STRICT_K,
    MODEL_FAMILIES,
    TIER_ORDER,
    normalize_tier_name,
    resolve_ollama_model_tag,
)
from .log_loader import load_simulation_directory
from .ollama_client import (
    find_missing_models,
    is_ollama_running,
    list_installed_models,
    pull_model,
)
from .plotting import generate_all_plots
from .reporting import export_all_reports
from .runner import SweepConfig, default_sweep_params_for_mode, run_precision_sweep
from .scorer import evaluate_all_episodes


def _handle_check_env(args: argparse.Namespace) -> int:
    ollama_path = shutil.which("ollama")
    tau2_path = shutil.which("tau2")
    uv_path = shutil.which("uv")
    running = is_ollama_running(args.ollama_base_url)

    status = {
        "ollama_binary": ollama_path,
        "ollama_running": running,
        "tau2_binary": tau2_path,
        "uv_binary": uv_path,
        "installed_models": [],
        "missing_default_models": [],
    }

    required: List[str] = [DEFAULT_PROPOSED_USER_SIMULATOR]
    for model_key in MODEL_FAMILIES:
        for tier in TIER_ORDER:
            required.append(resolve_ollama_model_tag(model_key, tier))

    if running:
        installed = list_installed_models(args.ollama_base_url)
        status["installed_models"] = sorted(installed.keys())
        status["missing_default_models"] = find_missing_models(required, installed)
    else:
        status["missing_default_models"] = required

    print(json.dumps(status, indent=2))
    return 0


def _handle_pull_models(args: argparse.Namespace) -> int:
    tags: List[str] = []
    for model_key in args.models:
        for tier in args.tiers:
            tier_name = normalize_tier_name(tier)
            tag = resolve_ollama_model_tag(model_key, tier_name)
            if tag not in tags:
                tags.append(tag)
    if args.user_simulator and args.user_simulator not in tags:
        tags.append(args.user_simulator)

    for tag in tags:
        print(f"Pulling {tag}...")
        if not args.dry_run:
            pull_model(tag)
    return 0


def _handle_sweep(args: argparse.Namespace) -> int:
    defaults = default_sweep_params_for_mode(args.mode)
    tiers = args.tiers if args.tiers else list(defaults["tiers"])
    user_simulator = args.user_simulator or str(defaults["user_simulator"])
    num_trials = args.num_trials if args.num_trials is not None else int(defaults["num_trials"])

    config = SweepConfig(
        mode=args.mode,
        models=args.models,
        tiers=tiers,
        domain=args.domain,
        num_tasks=args.num_tasks,
        num_trials=num_trials,
        max_errors=args.max_errors,
        user_simulator=user_simulator,
        output_dir=Path(args.output_dir),
        ollama_base_url=args.ollama_base_url,
        litellm_prefix=args.litellm_prefix,
        tau2_dir=Path(args.tau2_dir) if args.tau2_dir else None,
        tau2_bin=args.tau2_bin,
        max_concurrency=args.max_concurrency,
        seed=args.seed,
        pull_missing=args.pull_missing,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
    )
    entries = run_precision_sweep(config)
    for entry in entries:
        print(
            f"[{entry.status}] {entry.model_family} {entry.tier} -> {' '.join(entry.command)}"
        )
    failed = any(entry.status == "failed" for entry in entries)
    return 1 if failed else 0


def _handle_analyze(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output_dir)
    episodes = load_simulation_directory(runs_dir)
    if not episodes:
        print(f"No simulation logs found under {runs_dir}", file=sys.stderr)
        return 1

    evaluations = evaluate_all_episodes(
        episodes,
        standard_k=args.standard_k,
        strict_k=args.strict_k,
        max_k=args.max_k,
    )
    exported = export_all_reports(evaluations, output_dir)
    for label, path in exported.items():
        print(f"{label}: {path}")

    if args.plots:
        plots_dir = output_dir / "figures"
        generated = generate_all_plots(exported["summary_json"], plots_dir)
        for plot_path in generated:
            print(f"figure: {plot_path}")
    return 0


def _handle_plot(args: argparse.Namespace) -> int:
    summary_path = Path(args.summary_json)
    output_dir = Path(args.output_dir)
    generated = generate_all_plots(summary_path, output_dir)
    for plot_path in generated:
        print(f"figure: {plot_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ebm-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_cmd = subparsers.add_parser("check-env")
    check_cmd.add_argument("--ollama-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    check_cmd.set_defaults(func=_handle_check_env)

    pull_cmd = subparsers.add_parser("pull-models")
    pull_cmd.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_FAMILIES.keys()),
        default=list(MODEL_FAMILIES.keys()),
    )
    pull_cmd.add_argument("--tiers", nargs="+", default=list(TIER_ORDER))
    pull_cmd.add_argument("--user-simulator", default=DEFAULT_PROPOSED_USER_SIMULATOR)
    pull_cmd.add_argument("--dry-run", action="store_true")
    pull_cmd.set_defaults(func=_handle_pull_models)

    sweep_cmd = subparsers.add_parser("sweep")
    sweep_cmd.add_argument(
        "--mode",
        choices=("proposed", "baseline", "reliability"),
        default="proposed",
    )
    sweep_cmd.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_FAMILIES.keys()),
        default=list(MODEL_FAMILIES.keys()),
    )
    sweep_cmd.add_argument("--tiers", nargs="+", default=None)
    sweep_cmd.add_argument("--domain", default=DEFAULT_DOMAIN)
    sweep_cmd.add_argument("--num-tasks", type=int, default=DEFAULT_NUM_TASKS)
    sweep_cmd.add_argument("--num-trials", type=int, default=None)
    sweep_cmd.add_argument("--max-errors", type=int, default=DEFAULT_MAX_ERRORS)
    sweep_cmd.add_argument("--user-simulator", default=None)
    sweep_cmd.add_argument("--output-dir", default="runs/latest")
    sweep_cmd.add_argument("--ollama-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    sweep_cmd.add_argument("--litellm-prefix", default=DEFAULT_LITELLM_PREFIX)
    sweep_cmd.add_argument("--tau2-dir", default=None)
    sweep_cmd.add_argument("--tau2-bin", default=None)
    sweep_cmd.add_argument("--max-concurrency", type=int, default=1)
    sweep_cmd.add_argument("--seed", type=int, default=42)
    sweep_cmd.add_argument("--pull-missing", action="store_true")
    sweep_cmd.add_argument("--skip-existing", action="store_true")
    sweep_cmd.add_argument("--dry-run", action="store_true")
    sweep_cmd.set_defaults(func=_handle_sweep)

    analyze_cmd = subparsers.add_parser("analyze")
    analyze_cmd.add_argument("--runs-dir", required=True)
    analyze_cmd.add_argument("--output-dir", default="outputs/latest")
    analyze_cmd.add_argument("--standard-k", type=int, default=DEFAULT_STANDARD_K)
    analyze_cmd.add_argument("--strict-k", type=int, default=DEFAULT_STRICT_K)
    analyze_cmd.add_argument("--max-k", type=int, default=DEFAULT_MAX_K)
    analyze_cmd.add_argument("--plots", action="store_true")
    analyze_cmd.set_defaults(func=_handle_analyze)

    plot_cmd = subparsers.add_parser("plot")
    plot_cmd.add_argument("--summary-json", required=True)
    plot_cmd.add_argument("--output-dir", default="outputs/figures")
    plot_cmd.set_defaults(func=_handle_plot)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
