"""Comprehensive benchmark comparison framework."""

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from ..models.base import BenchmarkModel
from ..performance import compare_performance
from ..validation import ValidationResult, validate_posterior_equivalence
from .aleator_runner import AleatorRunner
from .pyro_runner import PyroRunner
from .stan_runner import StanRunner


def _safe_extract_samples(result: dict[str, Any] | None, model: BenchmarkModel) -> dict[str, np.ndarray]:
    """Safely extract samples from results, handling different data formats.

    Args:
        result: Result dictionary from a sampler (may be None)
        model: Model instance for getting expected parameter names

    Returns:
        Dictionary mapping parameter names to sample arrays

    """
    if not result or "samples" not in result:
        # No samples available
        expected_params = model.expected_parameters()
        return {param: np.array([]) for param in expected_params or ["theta"]}

    samples = result["samples"]

    if isinstance(samples, dict):
        # Samples are already in dictionary format
        return {key: np.asarray(value) for key, value in samples.items()}

    elif isinstance(samples, np.ndarray):
        # Samples are a numpy array, need to map to parameter names
        expected_params = model.expected_parameters()
        if len(expected_params) == 1:
            return {expected_params[0]: samples}
        elif len(expected_params) == 0:
            return {"theta": samples}
        else:
            # Multi-parameter case - for now use first parameter name
            print(f"Warning: Multi-parameter model but samples returned as single array. Using {expected_params[0]}.")
            return {expected_params[0]: samples}

    else:
        # Unknown format, return empty
        expected_params = model.expected_parameters()
        return {param: np.array([]) for param in expected_params or ["theta"]}


def _safe_extract_chains(result: dict[str, Any] | None, param_name: str) -> list[np.ndarray] | None:
    """Safely extract chain data for a specific parameter.

    Args:
        result: Result dictionary from a sampler (may be None)
        param_name: Name of parameter to extract

    Returns:
        List of chain arrays or None if not available

    """
    if not result or "chains" not in result:
        return None

    chains = result["chains"]
    if not chains:
        return None

    try:
        return [np.asarray(chain[param_name]) for chain in chains if param_name in chain]
    except (KeyError, TypeError):
        return None


@dataclass
class ComparisonResult:
    """Results from comparing implementations."""

    model_name: str
    aleator_result: dict[str, Any] | None
    aleator_nuts_result: dict[str, Any] | None  # Add NUTS result
    stan_result: dict[str, Any] | None
    pyro_result: dict[str, Any] | None

    # Cross-validation results
    aleator_vs_stan: ValidationResult | None = None
    aleator_vs_pyro: ValidationResult | None = None
    aleator_nuts_vs_stan: ValidationResult | None = None  # NUTS comparison
    aleator_nuts_vs_pyro: ValidationResult | None = None  # NUTS comparison
    stan_vs_pyro: ValidationResult | None = None

    # Performance comparisons
    aleator_vs_stan_perf: dict[str, float] | None = None
    aleator_vs_pyro_perf: dict[str, float] | None = None
    aleator_nuts_vs_stan_perf: dict[str, float] | None = None  # NUTS performance
    aleator_nuts_vs_pyro_perf: dict[str, float] | None = None  # NUTS performance

    # Analytical validation (if available)
    aleator_vs_analytical: ValidationResult | None = None
    aleator_nuts_vs_analytical: ValidationResult | None = None  # NUTS validation
    stan_vs_analytical: ValidationResult | None = None
    pyro_vs_analytical: ValidationResult | None = None


class BenchmarkComparison:
    """Main class for running comprehensive benchmarks."""

    def __init__(
        self,
        output_dir: Path | str = "benchmark_results",
        enable_stan: bool = True,
        enable_pyro: bool = True,
        console: Console | None = None,
    ) -> None:
        """Initialize benchmark comparison.

        Args:
            output_dir: Directory to save results
            enable_stan: Whether to run Stan comparisons
            enable_pyro: Whether to run Pyro comparisons
            console: Rich console for output

        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.console = console or Console()

        # Initialize runners
        self.aleator_runner = AleatorRunner()

        self.stan_runner = None
        if enable_stan:
            try:
                self.stan_runner = StanRunner()
                self.console.print("✓ Stan runner initialized", style="green")
            except Exception as e:
                self.console.print(f"⚠ Stan runner failed to initialize: {e}", style="yellow")

        self.pyro_runner = None
        if enable_pyro:
            try:
                self.pyro_runner = PyroRunner()
                self.console.print("✓ Pyro runner initialized", style="green")
            except Exception as e:
                self.console.print(f"⚠ Pyro runner failed to initialize: {e}", style="yellow")

    def run_single_benchmark(
        self,
        model: BenchmarkModel,
        mcmc_config: dict[str, Any] | None = None,
        save_results: bool = True,
    ) -> ComparisonResult:
        """Run benchmark for a single model across all implementations.

        Args:
            model: Model to benchmark
            mcmc_config: MCMC configuration (chains, samples, etc.)
            save_results: Whether to save results to disk

        Returns:
            Comparison results

        """
        if mcmc_config is None:
            mcmc_config = {
                "chains": 4,
                "warmup": 1000,
                "samples": 1000,
                "thin": 1,
                "seed": 42,
            }

        self.console.print(f"\n🔬 Benchmarking: {model.name}", style="bold blue")
        self.console.print(f"   {model.description}")

        # Run Aleator with Metropolis-Hastings
        self.console.print("   Running Aleator (Metropolis-Hastings)...", end="")
        start_time = time.time()
        try:
            # Metropolis-Hastings configuration
            mh_params = {
                "chains": mcmc_config.get("chains", 4),
                "warmup": mcmc_config.get("warmup", 1000),
                "samples": mcmc_config.get("samples", 1000),
                "thin": mcmc_config.get("thin", 1),
                "seed": mcmc_config.get("seed"),
                "step_size": mcmc_config.get("step_size", 0.1),  # MH uses smaller step size
            }

            aleator_result = self.aleator_runner.run_metropolis_hastings(model, **mh_params)
            aleator_result["algorithm"] = "Metropolis-Hastings"  # Add algorithm indicator
            aleator_time = time.time() - start_time
            self.console.print(f" ✓ ({aleator_time:.1f}s)", style="green")
        except Exception as e:
            aleator_result = None
            self.console.print(f" ✗ Error: {e}", style="red")

        # Run Aleator with NUTS (if available)
        aleator_nuts_result = None
        if self.aleator_runner.nuts_available:
            self.console.print("   Running Aleator (NUTS)...", end="")
            start_time = time.time()
            try:
                # NUTS configuration
                nuts_params = {
                    "chains": mcmc_config.get("chains", 4),
                    "warmup": mcmc_config.get("warmup", 1000),
                    "samples": mcmc_config.get("samples", 1000),
                    "seed": mcmc_config.get("seed"),
                    "target_accept_prob": mcmc_config.get("target_accept_prob", 0.8),
                    "max_tree_depth": mcmc_config.get("max_tree_depth", 10),
                }

                aleator_nuts_result = self.aleator_runner.run_nuts(model, **nuts_params)
                aleator_nuts_result["algorithm"] = "NUTS"  # Add algorithm indicator
                nuts_time = time.time() - start_time
                self.console.print(f" ✓ ({nuts_time:.1f}s)", style="green")
            except Exception as e:
                self.console.print(f" ✗ Error: {e}", style="red")

        # Run Stan with NUTS
        stan_result = None
        if self.stan_runner:
            self.console.print("   Running Stan (NUTS)...", end="")
            start_time = time.time()
            try:
                # Stan uses adapt_delta for target acceptance rate
                stan_params = {
                    "chains": mcmc_config.get("chains", 4),
                    "iter_warmup": mcmc_config.get("warmup", 1000),
                    "iter_sampling": mcmc_config.get("samples", 1000),
                    "thin": mcmc_config.get("thin", 1),
                    "seed": mcmc_config.get("seed"),
                    "adapt_delta": mcmc_config.get("adapt_delta", 0.8),  # Explicit for consistency
                }

                stan_result = self.stan_runner.run_sampling(model, **stan_params)
                stan_result["algorithm"] = "NUTS"  # Add algorithm indicator
                stan_time = time.time() - start_time
                self.console.print(f" ✓ ({stan_time:.1f}s)", style="green")
            except Exception as e:
                self.console.print(f" ✗ Error: {e}", style="red")

        # Run Pyro with NUTS
        pyro_result = None
        if self.pyro_runner:
            self.console.print("   Running Pyro (NUTS)...", end="")
            start_time = time.time()
            try:
                # Pyro NUTS configuration
                pyro_params = {
                    "num_samples": mcmc_config.get("samples", 1000),
                    "warmup_steps": mcmc_config.get("warmup", 1000),
                    "num_chains": mcmc_config.get("chains", 4),
                    "thin": mcmc_config.get("thin", 1),
                    "seed": mcmc_config.get("seed"),
                    "step_size": mcmc_config.get("step_size", 1.0),
                    "target_accept_prob": mcmc_config.get("target_accept_prob", 0.8),  # Explicit for consistency
                }

                pyro_result = self.pyro_runner.run_sampling(model, **pyro_params)
                pyro_result["algorithm"] = "NUTS"  # Add algorithm indicator
                pyro_time = time.time() - start_time
                self.console.print(f" ✓ ({pyro_time:.1f}s)", style="green")
            except Exception as e:
                self.console.print(f" ✗ Error: {e}", style="red")

        # Perform comparisons
        comparison_result = ComparisonResult(
            model_name=model.name,
            aleator_result=aleator_result,
            aleator_nuts_result=aleator_nuts_result,
            stan_result=stan_result,
            pyro_result=pyro_result,
        )

        # Cross-validation between implementations
        if aleator_result and stan_result:
            # Safely extract samples from both implementations
            aleator_samples = _safe_extract_samples(aleator_result, model)
            stan_samples = _safe_extract_samples(stan_result, model)

            # Find common parameters (use first common parameter)
            common_params = set(aleator_samples.keys()) & set(stan_samples.keys())
            if common_params:
                param_name = next(iter(common_params))

                # Extract chain data if available
                aleator_chain_data = _safe_extract_chains(aleator_result, param_name)
                stan_chain_data = _safe_extract_chains(stan_result, param_name)

                comparison_result.aleator_vs_stan = validate_posterior_equivalence(
                    aleator_samples[param_name],
                    stan_samples[param_name],
                    aleator_chain_data,
                    stan_chain_data,
                )
                comparison_result.aleator_vs_stan_perf = compare_performance(
                    aleator_result["benchmark_result"],
                    stan_result["benchmark_result"],
                )

        if aleator_result and pyro_result:
            # Safely extract samples from both implementations
            aleator_samples = _safe_extract_samples(aleator_result, model)
            pyro_samples = _safe_extract_samples(pyro_result, model)

            # Find common parameters (use first common parameter)
            common_params = set(aleator_samples.keys()) & set(pyro_samples.keys())
            if common_params:
                param_name = next(iter(common_params))

                # Extract chain data if available
                aleator_chain_data = _safe_extract_chains(aleator_result, param_name)
                pyro_chain_data = _safe_extract_chains(pyro_result, param_name)

                comparison_result.aleator_vs_pyro = validate_posterior_equivalence(
                    aleator_samples[param_name],
                    pyro_samples[param_name],
                    aleator_chain_data,
                    pyro_chain_data,
                )
                comparison_result.aleator_vs_pyro_perf = compare_performance(
                    aleator_result["benchmark_result"],
                    pyro_result["benchmark_result"],
                )

        # Add NUTS comparisons
        if aleator_nuts_result and stan_result:
            # Safely extract samples from both implementations
            nuts_samples = _safe_extract_samples(aleator_nuts_result, model)
            stan_samples = _safe_extract_samples(stan_result, model)

            # Find common parameters (use first common parameter)
            common_params = set(nuts_samples.keys()) & set(stan_samples.keys())
            if common_params:
                param_name = next(iter(common_params))

                # Extract chain data if available
                nuts_chain_data = _safe_extract_chains(aleator_nuts_result, param_name)
                stan_chain_data = _safe_extract_chains(stan_result, param_name)

                comparison_result.aleator_nuts_vs_stan = validate_posterior_equivalence(
                    nuts_samples[param_name],
                    stan_samples[param_name],
                    nuts_chain_data,
                    stan_chain_data,
                )
                comparison_result.aleator_nuts_vs_stan_perf = compare_performance(
                    aleator_nuts_result["benchmark_result"],
                    stan_result["benchmark_result"],
                )

        if aleator_nuts_result and pyro_result:
            # Safely extract samples from both implementations
            nuts_samples = _safe_extract_samples(aleator_nuts_result, model)
            pyro_samples = _safe_extract_samples(pyro_result, model)

            # Find common parameters (use first common parameter)
            common_params = set(nuts_samples.keys()) & set(pyro_samples.keys())
            if common_params:
                param_name = next(iter(common_params))

                # Extract chain data if available
                nuts_chain_data = _safe_extract_chains(aleator_nuts_result, param_name)
                pyro_chain_data = _safe_extract_chains(pyro_result, param_name)

                comparison_result.aleator_nuts_vs_pyro = validate_posterior_equivalence(
                    nuts_samples[param_name],
                    pyro_samples[param_name],
                    nuts_chain_data,
                    pyro_chain_data,
                )
                comparison_result.aleator_nuts_vs_pyro_perf = compare_performance(
                    aleator_nuts_result["benchmark_result"],
                    pyro_result["benchmark_result"],
                )

        if stan_result and pyro_result:
            # Safely extract samples from both implementations
            stan_samples = _safe_extract_samples(stan_result, model)
            pyro_samples = _safe_extract_samples(pyro_result, model)

            # Find common parameters (use first common parameter)
            common_params = set(stan_samples.keys()) & set(pyro_samples.keys())
            if common_params:
                param_name = next(iter(common_params))

                # Extract chain data if available
                stan_chain_data = _safe_extract_chains(stan_result, param_name)
                pyro_chain_data = _safe_extract_chains(pyro_result, param_name)

                comparison_result.stan_vs_pyro = validate_posterior_equivalence(
                    stan_samples[param_name],
                    pyro_samples[param_name],
                    stan_chain_data,
                    pyro_chain_data,
                )

        # Analytical validation (if available)
        analytical = model.analytical_solution()
        if analytical:
            if aleator_result:
                # Safely extract samples
                aleator_samples = _safe_extract_samples(aleator_result, model)
                if aleator_samples:
                    # Get the first parameter's samples
                    param_name = next(iter(aleator_samples.keys()))
                    aleator_param_samples = aleator_samples[param_name]

                    if len(aleator_param_samples) > 0:
                        # Use modern RNG for reproducible analytical samples
                        rng = np.random.default_rng(42)
                        analytical_samples = rng.normal(analytical.mean, analytical.std, len(aleator_param_samples))
                        comparison_result.aleator_vs_analytical = validate_posterior_equivalence(
                            aleator_param_samples,
                            analytical_samples,
                            true_value=analytical.mean if isinstance(analytical.mean, float) else None,
                        )

            # Add NUTS analytical validation
            if aleator_nuts_result:
                # Safely extract samples
                nuts_samples = _safe_extract_samples(aleator_nuts_result, model)
                if nuts_samples:
                    # Get the first parameter's samples
                    param_name = next(iter(nuts_samples.keys()))
                    nuts_param_samples = nuts_samples[param_name]

                    if len(nuts_param_samples) > 0:
                        # Use modern RNG for reproducible analytical samples
                        rng = np.random.default_rng(42)
                        analytical_samples = rng.normal(analytical.mean, analytical.std, len(nuts_param_samples))
                        comparison_result.aleator_nuts_vs_analytical = validate_posterior_equivalence(
                            nuts_param_samples,
                            analytical_samples,
                            true_value=analytical.mean if isinstance(analytical.mean, float) else None,
                        )

            if stan_result:
                # Safely extract Stan samples
                stan_samples = _safe_extract_samples(stan_result, model)
                if stan_samples:
                    param_name = next(iter(stan_samples.keys()))
                    stan_param_samples = stan_samples[param_name]

                    if len(stan_param_samples) > 0:
                        # Use modern RNG for reproducible analytical samples
                        rng = np.random.default_rng(43)
                        analytical_samples = rng.normal(analytical.mean, analytical.std, len(stan_param_samples))
                        comparison_result.stan_vs_analytical = validate_posterior_equivalence(
                            stan_param_samples,
                            analytical_samples,
                            true_value=analytical.mean if isinstance(analytical.mean, float) else None,
                        )

            if pyro_result:
                # Safely extract Pyro samples
                pyro_samples = _safe_extract_samples(pyro_result, model)
                if pyro_samples:
                    param_name = next(iter(pyro_samples.keys()))
                    pyro_param_samples = pyro_samples[param_name]

                    if len(pyro_param_samples) > 0:
                        # Use modern RNG for reproducible analytical samples
                        rng = np.random.default_rng(44)
                        analytical_samples = rng.normal(analytical.mean, analytical.std, len(pyro_param_samples))
                        comparison_result.pyro_vs_analytical = validate_posterior_equivalence(
                            pyro_param_samples,
                            analytical_samples,
                            true_value=analytical.mean if isinstance(analytical.mean, float) else None,
                        )

        # Save results
        if save_results:
            self.save_comparison_result(comparison_result)

        # Display summary
        self.display_comparison_summary(comparison_result)

        return comparison_result

    def run_benchmark_suite(
        self,
        models: Sequence[BenchmarkModel],
        mcmc_config: dict[str, Any] | None = None,
    ) -> list[ComparisonResult]:
        """Run benchmarks for multiple models.

        Args:
            models: List of models to benchmark
            mcmc_config: MCMC configuration

        Returns:
            List of comparison results

        """
        self.console.print(f"\n🚀 Running benchmark suite with {len(models)} models", style="bold magenta")

        results = []
        for i, model in enumerate(models, 1):
            self.console.print(f"\n[{i}/{len(models)}]", style="bold")

            result = self.run_single_benchmark(model, mcmc_config)
            results.append(result)

        # Generate summary report
        self.generate_summary_report(results)

        return results

    def save_comparison_result(self, result: ComparisonResult) -> None:
        """Save comparison result to disk."""
        # Convert to serializable format
        result_dict = asdict(result)

        # Handle non-serializable objects
        def make_serializable(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if hasattr(obj, "__dict__"):
                return str(obj)  # Fallback for complex objects
            return obj

        # Recursively process the dictionary
        def process_dict(d: dict[str, Any]) -> dict[str, Any]:
            processed: dict[str, Any] = {}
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

        # Save to JSON
        output_file = self.output_dir / f"{result.model_name}_results.json"
        with open(output_file, "w") as f:
            json.dump(serializable_result, f, indent=2)

        self.console.print(f"   📁 Results saved to {output_file}", style="dim")

    def display_comparison_summary(self, result: ComparisonResult) -> None:
        """Display a summary of comparison results."""
        # Create summary table
        table = Table(title=f"Summary: {result.model_name}")
        table.add_column("Implementation", style="cyan")
        table.add_column("ESS", justify="right")
        table.add_column("ESS/sec", justify="right")
        table.add_column("R-hat", justify="right")
        table.add_column("Time (s)", justify="right")
        table.add_column("Memory (MB)", justify="right")

        # Add Aleator MH row
        if result.aleator_result:
            bench = result.aleator_result["benchmark_result"]
            table.add_row(
                "Aleator (MH)",
                f"{bench.effective_sample_size:.0f}",
                f"{bench.ess_per_second:.1f}",
                f"{bench.r_hat_final:.3f}",
                f"{bench.elapsed_seconds:.1f}",
                f"{bench.peak_memory_mb:.1f}",
            )

        # Add Aleator NUTS row
        if result.aleator_nuts_result:
            bench = result.aleator_nuts_result["benchmark_result"]
            table.add_row(
                "Aleator (NUTS)",
                f"{bench.effective_sample_size:.0f}",
                f"{bench.ess_per_second:.1f}",
                f"{bench.r_hat_final:.3f}",
                f"{bench.elapsed_seconds:.1f}",
                f"{bench.peak_memory_mb:.1f}",
            )

        # Add Stan row
        if result.stan_result:
            bench = result.stan_result["benchmark_result"]
            table.add_row(
                "Stan",
                f"{bench.effective_sample_size:.0f}",
                f"{bench.ess_per_second:.1f}",
                f"{bench.r_hat_final:.3f}",
                f"{bench.elapsed_seconds:.1f}",
                f"{bench.peak_memory_mb:.1f}",
            )

        # Add Pyro row
        if result.pyro_result:
            bench = result.pyro_result["benchmark_result"]
            table.add_row(
                "Pyro",
                f"{bench.effective_sample_size:.0f}",
                f"{bench.ess_per_second:.1f}",
                f"{bench.r_hat_final:.3f}",
                f"{bench.elapsed_seconds:.1f}",
                f"{bench.peak_memory_mb:.1f}",
            )

        self.console.print(table)

        # Validation summary
        if result.aleator_vs_stan:
            validation = result.aleator_vs_stan
            status = "✓" if validation.is_mathematically_equivalent() else "✗"
            self.console.print(f"   Aleator (MH) vs Stan: {status} (KS p-value: {validation.ks_test_p_value:.3f})")

        if result.aleator_nuts_vs_stan:
            validation = result.aleator_nuts_vs_stan
            status = "✓" if validation.is_mathematically_equivalent() else "✗"
            self.console.print(f"   Aleator (NUTS) vs Stan: {status} (KS p-value: {validation.ks_test_p_value:.3f})")

        if result.aleator_vs_pyro:
            validation = result.aleator_vs_pyro
            status = "✓" if validation.is_mathematically_equivalent() else "✗"
            self.console.print(f"   Aleator (MH) vs Pyro: {status} (KS p-value: {validation.ks_test_p_value:.3f})")

        if result.aleator_nuts_vs_pyro:
            validation = result.aleator_nuts_vs_pyro
            status = "✓" if validation.is_mathematically_equivalent() else "✗"
            self.console.print(f"   Aleator (NUTS) vs Pyro: {status} (KS p-value: {validation.ks_test_p_value:.3f})")

    def generate_summary_report(self, results: list[ComparisonResult]) -> None:
        """Generate comprehensive summary report."""
        self.console.print("\n📊 BENCHMARK SUMMARY REPORT", style="bold green")

        # Overall statistics
        total_models = len(results)
        successful_aleator = sum(1 for r in results if r.aleator_result)
        successful_stan = sum(1 for r in results if r.stan_result)
        successful_pyro = sum(1 for r in results if r.pyro_result)

        self.console.print(f"   Total models: {total_models}")
        self.console.print(
            f"   Successful runs - Aleator: {successful_aleator}, Stan: {successful_stan}, Pyro: {successful_pyro}",
        )

        # Mathematical equivalence summary
        if successful_aleator > 0:
            aleator_stan_equiv = sum(
                1 for r in results if r.aleator_vs_stan and r.aleator_vs_stan.is_mathematically_equivalent()
            )
            aleator_pyro_equiv = sum(
                1 for r in results if r.aleator_vs_pyro and r.aleator_vs_pyro.is_mathematically_equivalent()
            )

            self.console.print("   Mathematical equivalence:")
            if successful_stan > 0:
                self.console.print(f"     Aleator vs Stan: {aleator_stan_equiv}/{successful_stan} models")
            if successful_pyro > 0:
                self.console.print(f"     Aleator vs Pyro: {aleator_pyro_equiv}/{successful_pyro} models")

        # Performance summary
        perf_summary = []
        for result in results:
            if result.aleator_vs_stan_perf:
                perf_summary.append(
                    {
                        "model": result.model_name,
                        "vs": "Stan",
                        **result.aleator_vs_stan_perf,
                    },
                )

            if result.aleator_vs_pyro_perf:
                perf_summary.append(
                    {
                        "model": result.model_name,
                        "vs": "Pyro",
                        **result.aleator_vs_pyro_perf,
                    },
                )

        if perf_summary:
            df = pd.DataFrame(perf_summary)

            # Save to CSV
            perf_file = self.output_dir / "performance_summary.csv"
            df.to_csv(perf_file, index=False)

            # Display average ratios
            if len(df) > 0:
                avg_ess_ratio = df["ess_ratio"].mean()
                avg_time_ratio = df["time_ratio"].mean()
                avg_memory_ratio = df["memory_ratio"].mean()

                self.console.print("\n   Average performance ratios (Aleator vs others):")
                self.console.print(f"     ESS ratio: {avg_ess_ratio:.2f}")
                self.console.print(f"     Time ratio: {avg_time_ratio:.2f}")
                self.console.print(f"     Memory ratio: {avg_memory_ratio:.2f}")

        # Save overall summary
        summary_file = self.output_dir / "benchmark_summary.json"
        summary_data = {
            "total_models": total_models,
            "successful_runs": {
                "aleator": successful_aleator,
                "stan": successful_stan,
                "pyro": successful_pyro,
            },
            "model_results": [r.model_name for r in results],
            "timestamp": time.time(),
        }

        with open(summary_file, "w") as f:
            json.dump(summary_data, f, indent=2)

        self.console.print(f"\n📁 Full results saved to: {self.output_dir}")

    def check_installations(self) -> None:
        """Check all installations and print status."""
        self.console.print("🔍 Checking installations...", style="bold")

        # Check Aleator
        aleator_status = self.aleator_runner.check_installation()
        if aleator_status["status"] == "ok":
            self.console.print("   ✓ Aleator: OK", style="green")
        else:
            self.console.print(f"   ✗ Aleator: {aleator_status.get('error', 'Unknown error')}", style="red")

        # Check Stan
        if self.stan_runner:
            stan_status = self.stan_runner.check_installation()
            if stan_status["status"] == "ok":
                self.console.print(f"   ✓ Stan: {stan_status.get('cmdstan_version', 'OK')}", style="green")
            else:
                self.console.print(f"   ✗ Stan: {stan_status.get('error', 'Unknown error')}", style="red")
        else:
            self.console.print("   - Stan: Disabled", style="dim")

        # Check Pyro
        if self.pyro_runner:
            pyro_status = self.pyro_runner.check_installation()
            if pyro_status["status"] == "ok":
                self.console.print(f"   ✓ Pyro: {pyro_status.get('pyro_version', 'OK')}", style="green")
            else:
                self.console.print(f"   ✗ Pyro: {pyro_status.get('error', 'Unknown error')}", style="red")
        else:
            self.console.print("   - Pyro: Disabled", style="dim")
