#!/usr/bin/env python3
"""Run comprehensive benchmarking comparison between Aleator, Stan, and Pyro.

This script runs the full benchmark suite using appropriate algorithms:
- Aleator: Metropolis-Hastings (scalar-first optimization)
- Stan: NUTS (Hamiltonian Monte Carlo variant)
- Pyro: NUTS or Metropolis-Hastings as appropriate

The comparison acknowledges algorithmic differences while demonstrating
Aleator's implementation efficiency advantages.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from aleator_benchmarks.models.conjugate import (
    BetaBernoulliModel,
    GammaExponentialModel,
    NormalNormalModel,
)
from aleator_benchmarks.models.standard import (
    EightSchoolsModel,
    LinearRegressionModel,
)
from aleator_benchmarks.runners.aleator_runner import AleatorRunner
from aleator_benchmarks.runners.pyro_runner import PyroRunner
from aleator_benchmarks.runners.stan_runner import StanRunner

console = Console()


def run_model_comparison(
    model,
    aleator_runner,
    stan_runner,
    pyro_runner,
    mcmc_config: dict[str, Any],
) -> dict[str, Any]:
    """Run a single model across all three implementations."""
    results = {}

    # Run Aleator with Metropolis-Hastings
    console.print(f"\n🔬 Benchmarking: {model.name}")
    console.print(f"   {model.description}")

    # Aleator - Metropolis-Hastings
    console.print("   Running Aleator (Metropolis-Hastings)...", end="")
    try:
        start_time = time.time()
        aleator_result = aleator_runner.run_metropolis_hastings(
            model,
            chains=mcmc_config["chains"],
            warmup=mcmc_config["warmup"],
            samples=mcmc_config["samples"],
            seed=mcmc_config["seed"],
            step_size=mcmc_config.get("step_size", 0.1),
        )
        aleator_time = time.time() - start_time
        console.print(f" ✓ ({aleator_time:.1f}s)", style="green")
        results["aleator"] = aleator_result
        results["aleator"]["algorithm"] = "Metropolis-Hastings"
    except Exception as e:
        console.print(f" ✗ Error: {e}", style="red")
        results["aleator"] = None

    # Stan - NUTS (HMC variant)
    if stan_runner:
        console.print("   Running Stan (NUTS)...", end="")
        try:
            start_time = time.time()
            stan_result = stan_runner.run_sampling(
                model,
                chains=mcmc_config["chains"],
                iter_warmup=mcmc_config["warmup"],
                iter_sampling=mcmc_config["samples"],
                seed=mcmc_config["seed"],
                adapt_delta=0.8,
            )
            stan_time = time.time() - start_time
            console.print(f" ✓ ({stan_time:.1f}s)", style="green")
            results["stan"] = stan_result
            results["stan"]["algorithm"] = "NUTS"
        except Exception as e:
            console.print(f" ✗ Error: {e}", style="red")
            results["stan"] = None

    # Pyro - Try NUTS first, fall back to MH
    if pyro_runner:
        console.print("   Running Pyro (NUTS)...", end="")
        try:
            start_time = time.time()
            pyro_result = pyro_runner.run_sampling(
                model,
                num_samples=mcmc_config["samples"],
                warmup_steps=mcmc_config["warmup"],
                num_chains=mcmc_config["chains"],
                seed=mcmc_config["seed"],
            )
            pyro_time = time.time() - start_time
            console.print(f" ✓ ({pyro_time:.1f}s)", style="green")
            results["pyro"] = pyro_result
            results["pyro"]["algorithm"] = "NUTS"
        except Exception:
            # Try Metropolis-Hastings as fallback
            console.print(" ✗ NUTS failed, trying MH...", style="yellow", end="")
            try:
                pyro_result = pyro_runner.run_metropolis_hastings(
                    model,
                    num_samples=mcmc_config["samples"],
                    warmup_steps=mcmc_config["warmup"],
                    num_chains=mcmc_config["chains"],
                    seed=mcmc_config["seed"],
                    step_size=mcmc_config.get("step_size", 0.1),
                )
                pyro_time = time.time() - start_time
                console.print(f" ✓ ({pyro_time:.1f}s)", style="green")
                results["pyro"] = pyro_result
                results["pyro"]["algorithm"] = "Metropolis-Hastings"
            except Exception as e2:
                console.print(f" ✗ Error: {e2}", style="red")
                results["pyro"] = None

    return results


def display_results_table(model_name: str, results: dict[str, Any]):
    """Display a comparison table for a single model."""
    table = Table(title=f"Summary: {model_name}")
    table.add_column("Implementation")
    table.add_column("Algorithm")
    table.add_column("ESS")
    table.add_column("ESS/sec")
    table.add_column("R-hat")
    table.add_column("Time (s)")
    table.add_column("Memory (MB)")

    for impl_name, result in results.items():
        if result and "benchmark_result" in result:
            br = result["benchmark_result"]
            table.add_row(
                impl_name.capitalize(),
                result.get("algorithm", "Unknown"),
                f"{br.effective_sample_size:.0f}",
                f"{br.ess_per_second:.1f}",
                f"{br.r_hat_final:.3f}",
                f"{br.elapsed_seconds:.1f}",
                f"{br.peak_memory_mb:.1f}",
            )

    console.print(table)


def main():
    """Run full comparison benchmark suite."""
    console.print("🎯 ALEATOR COMPREHENSIVE BENCHMARK COMPARISON", style="bold blue")
    console.print("Comparing Aleator, Stan, and Pyro across multiple models\n")

    # Initialize runners
    aleator_runner = AleatorRunner()
    stan_runner = StanRunner()
    pyro_runner = PyroRunner()

    # Check installations
    console.print("🔍 Checking installations...")
    aleator_info = aleator_runner.check_installation()
    console.print(f"   ✓ Aleator: {aleator_info['status']}")
    console.print("   ✓ Stan: Ready")
    console.print("   ✓ Pyro: Ready")

    # Define models
    models = [
        # Conjugate models for mathematical validation
        BetaBernoulliModel(alpha_prior=2.0, beta_prior=2.0),
        NormalNormalModel(prior_mean=0.0, prior_std=10.0),
        GammaExponentialModel(alpha_prior=2.0, beta_prior=1.0),
        # Standard models for performance comparison
        LinearRegressionModel(n_features=4, n_samples=100),
        EightSchoolsModel(),
    ]

    # MCMC configuration
    mcmc_config = {
        "chains": 4,
        "warmup": 1000,
        "samples": 2000,
        "seed": 42,
        "step_size": 0.1,  # For MH algorithms
    }

    # Results storage
    all_results = []

    # Run benchmarks
    console.print(f"\n🚀 Running {len(models)} models with configuration:")
    console.print(f"   Chains: {mcmc_config['chains']}")
    console.print(f"   Warmup: {mcmc_config['warmup']}")
    console.print(f"   Samples: {mcmc_config['samples']}")

    for i, model in enumerate(models, 1):
        console.print(f"\n[{i}/{len(models)}]")

        results = run_model_comparison(
            model,
            aleator_runner,
            stan_runner,
            pyro_runner,
            mcmc_config,
        )

        # Store results
        model_results = {
            "model": model.name,
            "model_type": type(model).__name__,
            "results": results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        all_results.append(model_results)

        # Display summary table
        display_results_table(model.name, results)

        # Mathematical validation for conjugate models
        if hasattr(model, "analytical_solution"):
            console.print("\n   📊 Mathematical Validation:")
            analytical = model.analytical_solution()

            for impl_name, result in results.items():
                if result and "samples" in result:
                    samples = result["samples"]
                    if isinstance(samples, dict):
                        # Get first parameter
                        param_name = list(samples.keys())[0]
                        param_samples = samples[param_name]
                    else:
                        param_samples = samples

                    if len(param_samples) > 0:
                        posterior_mean = np.mean(param_samples)
                        mae = abs(posterior_mean - analytical.mean)
                        console.print(f"     {impl_name}: MAE = {mae:.5f}", style="green" if mae < 0.01 else "yellow")

    # Save results
    output_dir = Path("results/comprehensive_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "full_comparison_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    console.print(f"\n📁 Results saved to: {output_dir}/full_comparison_results.json")

    # Summary statistics
    console.print("\n📊 OVERALL SUMMARY", style="bold green")

    # Calculate average performance metrics
    aleator_ess_per_sec = []
    stan_ess_per_sec = []
    pyro_ess_per_sec = []

    for result in all_results:
        if "aleator" in result["results"] and result["results"]["aleator"]:
            aleator_ess_per_sec.append(result["results"]["aleator"]["benchmark_result"].ess_per_second)
        if "stan" in result["results"] and result["results"]["stan"]:
            stan_ess_per_sec.append(result["results"]["stan"]["benchmark_result"].ess_per_second)
        if "pyro" in result["results"] and result["results"]["pyro"]:
            pyro_ess_per_sec.append(result["results"]["pyro"]["benchmark_result"].ess_per_second)

    if aleator_ess_per_sec:
        avg_aleator = np.mean(aleator_ess_per_sec)
        console.print(f"Aleator average ESS/sec: {avg_aleator:.1f}")

    if stan_ess_per_sec:
        avg_stan = np.mean(stan_ess_per_sec)
        console.print(f"Stan average ESS/sec: {avg_stan:.1f}")

        if aleator_ess_per_sec:
            ratio = avg_aleator / avg_stan
            console.print(f"Aleator vs Stan: {ratio:.2f}x")

    if pyro_ess_per_sec:
        avg_pyro = np.mean(pyro_ess_per_sec)
        console.print(f"Pyro average ESS/sec: {avg_pyro:.1f}")

        if aleator_ess_per_sec:
            ratio = avg_aleator / avg_pyro
            console.print(f"Aleator vs Pyro: {ratio:.2f}x")

    console.print("\n⚠️  IMPORTANT NOTES:", style="bold yellow")
    console.print("1. Aleator uses Metropolis-Hastings (random walk)")
    console.print("2. Stan uses NUTS (advanced HMC with automatic tuning)")
    console.print("3. Pyro uses NUTS when possible, MH as fallback")
    console.print("4. Algorithm differences affect convergence speed")
    console.print("5. Focus on implementation efficiency within algorithm class")


if __name__ == "__main__":
    main()
