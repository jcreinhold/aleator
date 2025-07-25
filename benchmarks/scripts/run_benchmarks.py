#!/usr/bin/env python3
"""Aleator Benchmarking Suite.

Comprehensive benchmarking of Aleator against Stan and Pyro implementations.
"""

import sys
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console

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

app = typer.Typer(
    name="aleator-benchmarks",
    help="Comprehensive benchmarking suite for Aleator MCMC",
    rich_markup_mode="markdown",
)

console = Console()


@app.command()
def check_installations() -> None:
    """Check that all required packages are installed and working."""
    comparison = BenchmarkComparison(console=console)
    comparison.check_installations()


@app.command()
def conjugate(
    output_dir: str = typer.Option("results/conjugate", help="Output directory for results"),
    chains: int = typer.Option(4, help="Number of MCMC chains"),
    warmup: int = typer.Option(1000, help="Number of warmup iterations"),
    samples: int = typer.Option(1000, help="Number of sampling iterations"),
    seed: int = typer.Option(42, help="Random seed"),
    enable_stan: bool = typer.Option(True, help="Enable Stan comparison"),
    enable_pyro: bool = typer.Option(True, help="Enable Pyro comparison"),
) -> None:
    """Run benchmarks on conjugate models with analytical solutions.

    These models have exact analytical posteriors, allowing for definitive
    validation of mathematical correctness.
    """
    console.print("🔬 Running conjugate model benchmarks", style="bold magenta")
    console.print("These models have analytical solutions for exact validation.")

    # Initialize comparison framework
    comparison = BenchmarkComparison(
        output_dir=output_dir,
        enable_stan=enable_stan,
        enable_pyro=enable_pyro,
        console=console,
    )

    # Define models
    models = [
        BetaBernoulliModel(alpha_prior=2.0, beta_prior=2.0),
        NormalNormalModel(prior_mean=0.0, prior_std=10.0, likelihood_std=1.0),
        GammaExponentialModel(alpha_prior=2.0, beta_prior=1.0),
    ]

    # MCMC configuration
    mcmc_config = {
        "chains": chains,
        "warmup": warmup,
        "samples": samples,
        "thin": 1,
        "seed": seed,
    }

    # Run benchmarks
    results = comparison.run_benchmark_suite(models, mcmc_config)

    # Validation summary
    console.print("\n✅ CONJUGATE MODEL VALIDATION", style="bold green")
    for result in results:
        if result.aleator_vs_analytical:
            valid = result.aleator_vs_analytical.is_mathematically_equivalent()
            status = "✓ PASS" if valid else "✗ FAIL"
            mae = result.aleator_vs_analytical.mean_absolute_error
            console.print(f"   {result.model_name}: {status} (MAE: {mae:.4f})")


@app.command()
def standard(
    output_dir: str = typer.Option("results/standard", help="Output directory for results"),
    chains: int = typer.Option(4, help="Number of MCMC chains"),
    warmup: int = typer.Option(1000, help="Number of warmup iterations"),
    samples: int = typer.Option(1000, help="Number of sampling iterations"),
    seed: int = typer.Option(42, help="Random seed"),
    enable_stan: bool = typer.Option(True, help="Enable Stan comparison"),
    enable_pyro: bool = typer.Option(True, help="Enable Pyro comparison"),
) -> None:
    """Run benchmarks on standard models used across PPL evaluations.

    These are non-conjugate models commonly used to benchmark PPL performance,
    including the famous Eight Schools hierarchical model.
    """
    console.print("🏛️ Running standard model benchmarks", style="bold magenta")
    console.print("Industry-standard models for PPL comparison.")

    # Initialize comparison framework
    comparison = BenchmarkComparison(
        output_dir=output_dir,
        enable_stan=enable_stan,
        enable_pyro=enable_pyro,
        console=console,
    )

    # Define models
    models = [
        EightSchoolsModel(),
        LogisticRegressionModel(n_features=3, n_samples=100),
        LinearRegressionModel(n_features=2, n_samples=50),
        HierarchicalLinearModel(n_groups=8, n_per_group=5),
    ]

    # MCMC configuration
    mcmc_config = {
        "chains": chains,
        "warmup": warmup,
        "samples": samples,
        "thin": 1,
        "seed": seed,
    }

    # Run benchmarks
    results = comparison.run_benchmark_suite(models, mcmc_config)

    # Cross-validation summary
    console.print("\n🔄 CROSS-VALIDATION RESULTS", style="bold green")
    for result in results:
        if result.aleator_vs_stan:
            valid = result.aleator_vs_stan.is_mathematically_equivalent()
            status = "✓ EQUIVALENT" if valid else "✗ DIFFERENT"
            ks_p = result.aleator_vs_stan.ks_test_p_value
            console.print(f"   {result.model_name} (Aleator vs Stan): {status} (KS p={ks_p:.3f})")


@app.command()
def challenging(
    output_dir: str = typer.Option("results/challenging", help="Output directory for results"),
    chains: int = typer.Option(4, help="Number of MCMC chains"),
    warmup: int = typer.Option(2000, help="Number of warmup iterations"),
    samples: int = typer.Option(2000, help="Number of sampling iterations"),
    seed: int = typer.Option(42, help="Random seed"),
    enable_stan: bool = typer.Option(True, help="Enable Stan comparison"),
    enable_pyro: bool = typer.Option(True, help="Enable Pyro comparison"),
) -> None:
    """Run benchmarks on challenging models designed to stress-test samplers.

    These models have difficult posterior geometries (funnels, bananas, high correlations)
    that expose sampler weaknesses and require careful tuning.
    """
    console.print("🔥 Running challenging model benchmarks", style="bold red")
    console.print("Models with difficult geometries that stress-test MCMC samplers.")

    # Initialize comparison framework
    comparison = BenchmarkComparison(
        output_dir=output_dir,
        enable_stan=enable_stan,
        enable_pyro=enable_pyro,
        console=console,
    )

    # Define models
    # Start with easier challenging models, then harder ones
    models = [
        BananaModel(curvature=0.1, scale=10.0),
        NealsFunnelModel(n_dimensions=10),
        HighDimensionalGaussianModel(n_dimensions=50, correlation=0.95),
        HorseshoeModel(n_features=30, sparsity=0.1),
    ]

    # MCMC configuration - more warmup for challenging models
    mcmc_config = {
        "chains": chains,
        "warmup": warmup,
        "samples": samples,
        "thin": 1,
        "seed": seed,
    }

    # Run benchmarks
    results = comparison.run_benchmark_suite(models, mcmc_config)

    # Performance summary
    console.print("\n⚡ CHALLENGING MODEL PERFORMANCE", style="bold yellow")
    for result in results:
        console.print(f"\n{result.model_name}:")

        # Aleator performance
        if result.aleator_result and result.aleator_result.benchmark_result:
            br = result.aleator_result.benchmark_result
            console.print(
                f"   Aleator: ESS={br.effective_sample_size:.0f}, "
                + f"R-hat={br.r_hat_final:.3f}, "
                + f"Time={br.elapsed_seconds:.1f}s"
            )

        # Comparison results
        if result.aleator_vs_stan:
            status = "✓" if result.aleator_vs_stan.is_performance_competitive() else "✗"
            console.print(f"   vs Stan: {status} " + f"(ESS ratio={result.aleator_vs_stan.ess_ratio:.2f})")


@app.command()
def performance(
    model: str = typer.Option("eight_schools", help="Model to benchmark"),
    output_dir: str = typer.Option("results/performance", help="Output directory"),
    chains: int = typer.Option(4, help="Number of MCMC chains"),
    samples_list: str = typer.Option("100,500,1000,2000", help="Comma-separated list of sample counts"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Run performance scaling analysis for a specific model.

    Tests how Aleator performance scales with increasing sample counts
    compared to Stan and Pyro.
    """
    console.print("📊 Running performance scaling analysis", style="bold magenta")

    # Parse sample counts
    try:
        sample_counts = [int(x.strip()) for x in samples_list.split(",")]
    except ValueError as e:
        console.print("❌ Invalid sample counts format. Use comma-separated integers.", style="red")
        raise typer.Exit(1) from e

    # Get model
    model_map = {
        "eight_schools": EightSchoolsModel(),
        "beta_bernoulli": BetaBernoulliModel(),
        "normal_normal": NormalNormalModel(),
        "logistic_regression": LogisticRegressionModel(),
        "linear_regression": LinearRegressionModel(),
    }

    if model not in model_map:
        console.print(f"❌ Unknown model: {model}. Available: {list(model_map.keys())}", style="red")
        raise typer.Exit(1)

    benchmark_model = model_map[model]

    # Initialize comparison framework
    comparison = BenchmarkComparison(
        output_dir=output_dir,
        enable_stan=True,
        enable_pyro=True,
        console=console,
    )

    # Run scaling analysis
    console.print(f"Model: {benchmark_model.name}")
    console.print(f"Sample counts: {sample_counts}")

    scaling_results = []

    for sample_count in sample_counts:
        console.print(f"\n📈 Testing with {sample_count} samples per chain")

        mcmc_config = {
            "chains": chains,
            "warmup": sample_count // 2,  # Warmup is half of samples
            "samples": sample_count,
            "thin": 1,
            "seed": seed,
        }

        result = comparison.run_single_benchmark(
            benchmark_model,
            mcmc_config,
            save_results=False,  # We'll save scaling results separately
        )

        scaling_results.append(
            {
                "sample_count": sample_count,
                "result": result,
            },
        )

    # Analyze scaling
    console.print("\n📊 SCALING ANALYSIS RESULTS", style="bold green")

    if scaling_results:
        # Create scaling summary
        scaling_data = []
        for entry in scaling_results:
            sample_count = entry["sample_count"]
            result = entry["result"]

            row = {"samples": sample_count}

            if result.aleator_result:
                bench = result.aleator_result["benchmark_result"]
                row.update(
                    {
                        "aleator_time": bench.elapsed_seconds,
                        "aleator_ess_per_sec": bench.ess_per_second,
                        "aleator_memory": bench.peak_memory_mb,
                    },
                )

            if result.stan_result:
                bench = result.stan_result["benchmark_result"]
                row.update(
                    {
                        "stan_time": bench.elapsed_seconds,
                        "stan_ess_per_sec": bench.ess_per_second,
                        "stan_memory": bench.peak_memory_mb,
                    },
                )

            if result.pyro_result:
                bench = result.pyro_result["benchmark_result"]
                row.update(
                    {
                        "pyro_time": bench.elapsed_seconds,
                        "pyro_ess_per_sec": bench.ess_per_second,
                        "pyro_memory": bench.peak_memory_mb,
                    },
                )

            scaling_data.append(row)

        # Save scaling results

        scaling_df = pd.DataFrame(scaling_data)
        scaling_file = Path(output_dir) / f"{model}_scaling_analysis.csv"
        scaling_df.to_csv(scaling_file, index=False)

        console.print(f"📁 Scaling analysis saved to: {scaling_file}")
        console.print("\nSample scaling efficiency (ESS/sec):")

        for row in scaling_data:
            samples = row["samples"]
            aleator_ess = row.get("aleator_ess_per_sec", "N/A")
            stan_ess = row.get("stan_ess_per_sec", "N/A")
            pyro_ess = row.get("pyro_ess_per_sec", "N/A")
            console.print(f"   {samples:4d} samples: Aleator={aleator_ess:>6}, Stan={stan_ess:>6}, Pyro={pyro_ess:>6}")


@app.command()
def full_suite(
    output_dir: str = typer.Option("results/full_suite", help="Output directory for results"),
    quick: bool = typer.Option(False, help="Quick mode with reduced sample counts"),
    enable_stan: bool = typer.Option(True, help="Enable Stan comparison"),
    enable_pyro: bool = typer.Option(True, help="Enable Pyro comparison"),
) -> None:
    """Run the complete benchmark suite across all model types.

    This runs both conjugate and standard models to provide a comprehensive
    evaluation of Aleator's correctness and performance.
    """
    console.print("🚀 Running FULL BENCHMARK SUITE", style="bold magenta")
    console.print("Comprehensive evaluation across all model types.")

    if quick:
        console.print("⚡ Quick mode: Reduced sample counts for faster execution")

    # Configuration
    if quick:
        mcmc_config = {"chains": 2, "warmup": 200, "samples": 200, "thin": 1, "seed": 42}
    else:
        mcmc_config = {"chains": 4, "warmup": 1000, "samples": 1000, "thin": 1, "seed": 42}

    # Initialize comparison framework
    comparison = BenchmarkComparison(
        output_dir=output_dir,
        enable_stan=enable_stan,
        enable_pyro=enable_pyro,
        console=console,
    )

    # All models
    all_models = [
        # Conjugate models
        BetaBernoulliModel(alpha_prior=2.0, beta_prior=2.0),
        NormalNormalModel(prior_mean=0.0, prior_std=10.0, likelihood_std=1.0),
        GammaExponentialModel(alpha_prior=2.0, beta_prior=1.0),
        # Standard models
        EightSchoolsModel(),
        LogisticRegressionModel(n_features=3, n_samples=100),
        LinearRegressionModel(n_features=2, n_samples=50),
    ]

    # Run comprehensive benchmark
    results = comparison.run_benchmark_suite(all_models, mcmc_config)

    # Final assessment
    console.print("\n🏆 FINAL ASSESSMENT", style="bold yellow")

    # Mathematical correctness
    conjugate_models = [r for r in results if r.model_name in ["beta_bernoulli", "normal_normal", "gamma_exponential"]]
    if conjugate_models:
        analytical_passes = sum(
            1
            for r in conjugate_models
            if r.aleator_vs_analytical and r.aleator_vs_analytical.is_mathematically_equivalent()
        )
        console.print(
            f"   Mathematical Correctness: {analytical_passes}/{len(conjugate_models)} conjugate models passed",
        )

    # Cross-platform equivalence
    stan_comparisons = [r.aleator_vs_stan for r in results if r.aleator_vs_stan]
    if stan_comparisons:
        stan_passes = sum(1 for v in stan_comparisons if v.is_mathematically_equivalent())
        console.print(f"   Stan Equivalence: {stan_passes}/{len(stan_comparisons)} models equivalent")

    pyro_comparisons = [r.aleator_vs_pyro for r in results if r.aleator_vs_pyro]
    if pyro_comparisons:
        pyro_passes = sum(1 for v in pyro_comparisons if v.is_mathematically_equivalent())
        console.print(f"   Pyro Equivalence: {pyro_passes}/{len(pyro_comparisons)} models equivalent")

    # Performance competitiveness
    stan_perf = [r.aleator_vs_stan for r in results if r.aleator_vs_stan]
    if stan_perf:
        competitive_stan = sum(1 for v in stan_perf if v.is_performance_competitive())
        console.print(f"   Stan Performance: {competitive_stan}/{len(stan_perf)} models competitive")

    pyro_perf = [r.aleator_vs_pyro for r in results if r.aleator_vs_pyro]
    if pyro_perf:
        competitive_pyro = sum(1 for v in pyro_perf if v.is_performance_competitive())
        console.print(f"   Pyro Performance: {competitive_pyro}/{len(pyro_perf)} models competitive")

    console.print(f"\n📁 Complete results available in: {output_dir}")


if __name__ == "__main__":
    app()
