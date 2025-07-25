#!/usr/bin/env python3
"""Systematic Cross-Platform Benchmark Execution Script.

This script runs comprehensive benchmarks across Aleator, Stan, and Pyro
for all available models with multiple runs for statistical reliability.
Results are saved for cross-platform analysis and comparison reports.
"""

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from aleator_benchmarks.models.challenging import (
    BananaModel,
    HighDimensionalGaussianModel,
    HorseshoeModel,
    NealsFunnelModel,
)
from aleator_benchmarks.models.conjugate import (
    BetaBernoulliModel,
    DirichletMultinomialModel,
    GammaExponentialModel,
    NormalNormalModel,
)
from aleator_benchmarks.models.standard import (
    EightSchoolsModel,
    HierarchicalLinearModel,
    LinearRegressionModel,
    LogisticRegressionModel,
)
from aleator_benchmarks.runners.comparison import BenchmarkComparison

logger = logging.getLogger(__name__)


def get_all_benchmark_models() -> dict[str, list[Any]]:
    """Get all available benchmark models organized by category."""
    return {
        "conjugate": [
            BetaBernoulliModel(),
            NormalNormalModel(),
            GammaExponentialModel(),
            DirichletMultinomialModel(),
        ],
        "standard": [
            EightSchoolsModel(),
            LogisticRegressionModel(),
            LinearRegressionModel(),
            HierarchicalLinearModel(),
        ],
        "challenging": [
            NealsFunnelModel(),
            BananaModel(),
            HighDimensionalGaussianModel(),
            HorseshoeModel(),
        ],
    }


def create_mcmc_configs() -> dict[str, dict[str, Any]]:
    """Create different MCMC configurations for comprehensive testing."""
    return {
        "quick": {
            "chains": 2,
            "warmup": 500,
            "samples": 500,
            "thin": 1,
            "seed": 42,
        },
        "standard": {
            "chains": 4,
            "warmup": 1000,
            "samples": 1000,
            "thin": 1,
            "seed": 42,
        },
        "intensive": {
            "chains": 4,
            "warmup": 2000,
            "samples": 2000,
            "thin": 1,
            "seed": 42,
        },
    }


def run_multiple_trials(
    comparison: BenchmarkComparison,
    model: Any,
    mcmc_config: dict[str, Any],
    num_trials: int = 3,
    console: Console | None = None,
) -> list[Any]:
    """Run multiple trials of the same benchmark for statistical reliability."""
    if console is None:
        console = Console()

    results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Running {num_trials} trials for {model.name}", total=num_trials)

        for trial in range(num_trials):
            # Use different seeds for each trial to ensure independence
            trial_config = mcmc_config.copy()
            trial_config["seed"] = mcmc_config["seed"] + trial * 1000

            progress.update(task, description=f"Trial {trial + 1}/{num_trials} for {model.name}")

            try:
                result = comparison.run_single_benchmark(
                    model,
                    mcmc_config=trial_config,
                    save_results=False,  # We'll save separately with trial info
                )

                # Add trial information to result
                result.trial_number = trial + 1
                result.trial_seed = trial_config["seed"]
                results.append(result)

            except Exception as e:
                console.print(f"   ✗ Trial {trial + 1} failed: {e}", style="red")
                continue

            progress.advance(task)

    return results


def save_multi_trial_results(
    results: list[Any],
    model_name: str,
    config_name: str,
    output_dir: Path,
    console: Console,
) -> None:
    """Save results from multiple trials with aggregated statistics."""
    if not results:
        console.print(f"   ⚠ No results to save for {model_name}", style="yellow")
        return

    # Prepare aggregated results
    aggregated_result = {
        "model_name": model_name,
        "config_name": config_name,
        "num_trials": len(results),
        "trials": [],
        "aggregated_stats": {},
    }

    # Convert individual trial results
    for result in results:
        result_dict = asdict(result)

        # Handle numpy arrays and non-serializable objects
        def make_serializable(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer | np.floating):
                return float(obj)
            elif hasattr(obj, "__dict__") and not isinstance(obj, str | int | float | bool | list | dict):
                return str(obj)
            return obj

        def process_dict(d: dict[str, Any]) -> dict[str, Any]:
            processed = {}
            for key, value in d.items():
                if isinstance(value, dict):
                    processed[key] = process_dict(value)
                elif isinstance(value, list):
                    processed[key] = [
                        process_dict(item) if isinstance(item, dict) else make_serializable(item) for item in value
                    ]
                else:
                    processed[key] = make_serializable(value)
            return processed

        serializable_result = process_dict(result_dict)
        aggregated_result["trials"].append(serializable_result)

    # Compute aggregated statistics across trials
    def extract_metric(results: list[Any], path: str) -> list[float]:
        """Extract a metric value from nested result dictionaries."""
        values = []
        for result in results:
            try:
                # Navigate through nested dictionary path
                current = result
                for key in path.split("."):
                    if hasattr(current, key):
                        current = getattr(current, key)
                    elif isinstance(current, dict) and key in current:
                        current = current[key]
                    else:
                        current = None
                        break

                if current is not None and isinstance(current, int | float):
                    values.append(float(current))
            except Exception:
                logger.exception("Error extracting metric")
                continue
        return values

    # Aggregate key performance metrics
    metrics_to_aggregate = [
        ("aleator_result.benchmark_result.samples_per_second", "aleator_throughput"),
        ("aleator_result.benchmark_result.ess_per_second", "aleator_ess_rate"),
        ("aleator_result.benchmark_result.peak_memory_mb", "aleator_memory"),
        ("aleator_result.benchmark_result.r_hat_final", "aleator_r_hat"),
        ("stan_result.benchmark_result.samples_per_second", "stan_throughput"),
        ("stan_result.benchmark_result.ess_per_second", "stan_ess_rate"),
        ("stan_result.benchmark_result.peak_memory_mb", "stan_memory"),
        ("stan_result.benchmark_result.r_hat_final", "stan_r_hat"),
        ("pyro_result.benchmark_result.samples_per_second", "pyro_throughput"),
        ("pyro_result.benchmark_result.ess_per_second", "pyro_ess_rate"),
        ("pyro_result.benchmark_result.peak_memory_mb", "pyro_memory"),
        ("pyro_result.benchmark_result.r_hat_final", "pyro_r_hat"),
    ]

    for metric_path, metric_name in metrics_to_aggregate:
        values = extract_metric(results, metric_path)
        if values:
            aggregated_result["aggregated_stats"][metric_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "median": float(np.median(values)),
                "n_trials": len(values),
            }

    # Save to file
    output_file = output_dir / f"{model_name}_{config_name}_multi_trial_results.json"
    with output_file.open("w") as f:
        json.dump(aggregated_result, f, indent=2)

    console.print(f"   📁 Multi-trial results saved to {output_file}", style="dim")


def main() -> None:  # noqa: PLR0915
    """Execute benchmark."""
    parser = argparse.ArgumentParser(
        description="Run systematic cross-platform benchmarks",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--config",
        choices=["quick", "standard", "intensive"],
        default="standard",
        help="MCMC configuration to use:\n"
        "  quick: 2 chains, 500 warmup/samples (fast testing)\n"
        "  standard: 4 chains, 1000 warmup/samples (default)\n"
        "  intensive: 4 chains, 2000 warmup/samples (thorough)",
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        choices=["conjugate", "standard", "challenging", "all"],
        default=["all"],
        help="Model categories to benchmark (default: all)",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of independent trials per model (default: 3)",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/cross_platform"),
        help="Output directory for results (default: results/cross_platform)",
    )

    parser.add_argument(
        "--disable-stan",
        action="store_true",
        help="Disable Stan benchmarks",
    )

    parser.add_argument(
        "--disable-pyro",
        action="store_true",
        help="Disable Pyro benchmarks",
    )

    parser.add_argument(
        "--single-trial",
        action="store_true",
        help="Run only single trials (no multi-trial statistics)",
    )

    args = parser.parse_args()

    console = Console()
    console.print("🚀 Cross-Platform Benchmark Suite", style="bold magenta")
    console.print(f"Configuration: {args.config}")
    console.print(f"Trials per model: {args.trials if not args.single_trial else 1}")
    console.print(f"Output directory: {args.output_dir}")

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Get models to benchmark
    all_models = get_all_benchmark_models()
    categories_to_run = ["conjugate", "standard", "challenging"] if "all" in args.categories else args.categories

    models_to_run = []
    for category in categories_to_run:
        if category in all_models:
            models_to_run.extend(all_models[category])
            console.print(f"   {category}: {len(all_models[category])} models")

    console.print(f"Total models to benchmark: {len(models_to_run)}")

    # Get MCMC configuration
    mcmc_configs = create_mcmc_configs()
    mcmc_config = mcmc_configs[args.config]

    # Initialize benchmark comparison
    comparison = BenchmarkComparison(
        output_dir=args.output_dir / "individual_results",
        enable_stan=not args.disable_stan,
        enable_pyro=not args.disable_pyro,
        console=console,
    )

    # Check installations
    comparison.check_installations()
    console.print()

    # Run benchmarks
    all_results = []
    start_time = time.time()

    for i, model in enumerate(models_to_run, 1):
        console.print(f"\n[{i}/{len(models_to_run)}] 🔬 Benchmarking: {model.name}", style="bold blue")
        console.print(f"   Model: {model.description}")

        if args.single_trial:
            # Single trial mode
            try:
                result = comparison.run_single_benchmark(model, mcmc_config=mcmc_config)
                all_results.append([result])  # Wrap in list for consistency
            except Exception as e:
                console.print(f"   ✗ Benchmark failed: {e}", style="red")
                all_results.append([])
        else:
            # Multi-trial mode
            trial_results = run_multiple_trials(comparison, model, mcmc_config, num_trials=args.trials, console=console)
            all_results.append(trial_results)

            # Save multi-trial results
            if trial_results:
                save_multi_trial_results(trial_results, model.name, args.config, args.output_dir, console)

    # Generate final summary
    total_time = time.time() - start_time
    successful_models = sum(1 for results in all_results if results)
    total_trials = sum(len(results) for results in all_results)

    console.print("\n📊 BENCHMARK EXECUTION COMPLETE", style="bold green")
    console.print(f"   Total time: {total_time:.1f} seconds")
    console.print(f"   Models attempted: {len(models_to_run)}")
    console.print(f"   Models with successful results: {successful_models}")
    console.print(f"   Total successful trials: {total_trials}")
    console.print(f"   Results saved to: {args.output_dir}")

    # Save execution summary
    execution_summary = {
        "config": args.config,
        "categories": categories_to_run,
        "trials_per_model": args.trials if not args.single_trial else 1,
        "total_models": len(models_to_run),
        "successful_models": successful_models,
        "total_trials": total_trials,
        "execution_time_seconds": total_time,
        "timestamp": time.time(),
        "models_run": [model.name for model in models_to_run],
        "enabled_platforms": {
            "aleator": True,
            "stan": not args.disable_stan,
            "pyro": not args.disable_pyro,
        },
    }

    with (args.output_dir / "execution_summary.json").open("w") as f:
        json.dump(execution_summary, f, indent=2)

    console.print("\n📈 Next steps:")
    console.print("   Run cross-platform analysis: python scripts/cross_platform_analysis.py")
    console.print("   Generate comparison report: python scripts/generate_comparison_report.py")


if __name__ == "__main__":
    main()
