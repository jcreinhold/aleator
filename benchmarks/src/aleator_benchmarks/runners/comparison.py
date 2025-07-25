"""Comprehensive benchmark comparison framework."""

import json
import time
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


@dataclass
class ComparisonResult:
    """Results from comparing implementations."""

    model_name: str
    aleator_result: dict[str, Any] | None
    stan_result: dict[str, Any] | None
    pyro_result: dict[str, Any] | None

    # Cross-validation results
    aleator_vs_stan: ValidationResult | None = None
    aleator_vs_pyro: ValidationResult | None = None
    stan_vs_pyro: ValidationResult | None = None

    # Performance comparisons
    aleator_vs_stan_perf: dict[str, float] | None = None
    aleator_vs_pyro_perf: dict[str, float] | None = None

    # Analytical validation (if available)
    aleator_vs_analytical: ValidationResult | None = None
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

        # Run Aleator
        self.console.print("   Running Aleator...", end="")
        start_time = time.time()
        try:
            aleator_result = self.aleator_runner.run_metropolis_hastings(model, **mcmc_config)
            aleator_time = time.time() - start_time
            self.console.print(f" ✓ ({aleator_time:.1f}s)", style="green")
        except Exception as e:
            aleator_result = None
            self.console.print(f" ✗ Error: {e}", style="red")

        # Run Stan
        stan_result = None
        if self.stan_runner:
            self.console.print("   Running Stan...", end="")
            start_time = time.time()
            try:
                stan_result = self.stan_runner.run_sampling(
                    model,
                    chains=mcmc_config["chains"],
                    iter_warmup=mcmc_config["warmup"],
                    iter_sampling=mcmc_config["samples"],
                    thin=mcmc_config["thin"],
                    seed=mcmc_config["seed"],
                )
                stan_time = time.time() - start_time
                self.console.print(f" ✓ ({stan_time:.1f}s)", style="green")
            except Exception as e:
                self.console.print(f" ✗ Error: {e}", style="red")

        # Run Pyro
        pyro_result = None
        if self.pyro_runner:
            self.console.print("   Running Pyro...", end="")
            start_time = time.time()
            try:
                pyro_result = self.pyro_runner.run_sampling(
                    model,
                    num_samples=mcmc_config["samples"],
                    warmup_steps=mcmc_config["warmup"],
                    num_chains=mcmc_config["chains"],
                    thin=mcmc_config["thin"],
                    seed=mcmc_config["seed"],
                )
                pyro_time = time.time() - start_time
                self.console.print(f" ✓ ({pyro_time:.1f}s)", style="green")
            except Exception as e:
                self.console.print(f" ✗ Error: {e}", style="red")

        # Perform comparisons
        comparison_result = ComparisonResult(
            model_name=model.name,
            aleator_result=aleator_result,
            stan_result=stan_result,
            pyro_result=pyro_result,
        )

        # Cross-validation between implementations
        if aleator_result and stan_result:
            # Extract samples for the first parameter (assuming single parameter)
            aleator_param = next(iter(aleator_result["samples"].keys()))
            stan_param = next(iter(stan_result["samples"].keys()))

            # Extract chain data if available
            aleator_chain_data = None
            if aleator_result.get("chains"):
                aleator_chain_data = [chain[aleator_param] for chain in aleator_result["chains"]]

            stan_chain_data = None
            if stan_result.get("chains"):
                stan_chain_data = [chain[stan_param] for chain in stan_result["chains"]]

            comparison_result.aleator_vs_stan = validate_posterior_equivalence(
                aleator_result["samples"][aleator_param],
                stan_result["samples"][stan_param],
                aleator_chain_data,
                stan_chain_data,
            )
            comparison_result.aleator_vs_stan_perf = compare_performance(
                aleator_result["benchmark_result"],
                stan_result["benchmark_result"],
            )

        if aleator_result and pyro_result:
            # Extract samples for the first parameter
            aleator_param = next(iter(aleator_result["samples"].keys()))
            pyro_param = next(iter(pyro_result["samples"].keys()))

            # Extract chain data if available
            aleator_chain_data = None
            if aleator_result.get("chains"):
                aleator_chain_data = [chain[aleator_param] for chain in aleator_result["chains"]]

            pyro_chain_data = None
            if pyro_result.get("chains"):
                pyro_chain_data = [chain[pyro_param] for chain in pyro_result["chains"]]

            comparison_result.aleator_vs_pyro = validate_posterior_equivalence(
                aleator_result["samples"][aleator_param],
                pyro_result["samples"][pyro_param],
                aleator_chain_data,
                pyro_chain_data,
            )
            comparison_result.aleator_vs_pyro_perf = compare_performance(
                aleator_result["benchmark_result"],
                pyro_result["benchmark_result"],
            )

        if stan_result and pyro_result:
            comparison_result.stan_vs_pyro = validate_posterior_equivalence(
                stan_result["samples"],
                pyro_result["samples"],
                stan_result.get("chains"),
                pyro_result.get("chains"),
            )

        # Analytical validation (if available)
        analytical = model.analytical_solution()
        if analytical:
            if aleator_result:
                # Get the first parameter's samples (assuming single parameter for now)
                param_name = next(iter(aleator_result["samples"].keys()))
                aleator_param_samples = aleator_result["samples"][param_name]

                comparison_result.aleator_vs_analytical = validate_posterior_equivalence(
                    aleator_param_samples,
                    np.random.normal(analytical.mean, analytical.std, len(aleator_param_samples)),
                    true_value=analytical.mean if isinstance(analytical.mean, float) else None,
                )

            if stan_result:
                comparison_result.stan_vs_analytical = validate_posterior_equivalence(
                    stan_result["samples"],
                    np.random.normal(analytical.mean, analytical.std, len(stan_result["samples"])),
                    true_value=analytical.mean if isinstance(analytical.mean, float) else None,
                )

            if pyro_result:
                comparison_result.pyro_vs_analytical = validate_posterior_equivalence(
                    pyro_result["samples"],
                    np.random.normal(analytical.mean, analytical.std, len(pyro_result["samples"])),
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
        models: list[BenchmarkModel],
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

        # Add Aleator row
        if result.aleator_result:
            bench = result.aleator_result["benchmark_result"]
            table.add_row(
                "Aleator",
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
            self.console.print(f"   Aleator vs Stan: {status} (KS p-value: {validation.ks_test_p_value:.3f})")

        if result.aleator_vs_pyro:
            validation = result.aleator_vs_pyro
            status = "✓" if validation.is_mathematically_equivalent() else "✗"
            self.console.print(f"   Aleator vs Pyro: {status} (KS p-value: {validation.ks_test_p_value:.3f})")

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
