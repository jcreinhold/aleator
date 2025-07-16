"""Aleator model execution with Python bindings."""

from typing import Any

import numpy as np

from ..models.base import BenchmarkModel
from ..performance import BenchmarkResult, PerformanceProfiler


class AleatorRunner:
    """Execute Aleator models via Python bindings."""

    def __init__(self) -> None:
        """Initialize Aleator runner."""
        try:
            import aleator_py

            self.aleator = aleator_py
        except ImportError as e:
            raise ImportError(
                "aleator_py not found. Please build the Python bindings first:\n"
                "cd aleator-py && maturin develop --release",
            ) from e

    def run_forward_sampling(
        self,
        model: BenchmarkModel,
        num_samples: int = 1000,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run forward sampling with Aleator.

        Args:
            model: Benchmark model to run
            num_samples: Number of samples to generate
            seed: Random seed
            **kwargs: Additional arguments

        Returns:
            Dictionary containing samples and timing info

        """
        # Get Aleator model function
        aleator_model = model.aleator_implementation()

        # Profile the sampling
        with PerformanceProfiler(num_samples) as profiler:
            # Run forward sampling
            samples = self.aleator.forward_sample(
                aleator_model,
                num_samples=num_samples,
                seed=seed,
            )

            # Update memory tracking
            profiler.update_peak_memory()

        # Convert to numpy array
        samples_array = np.array(samples)

        # Create benchmark result
        timing_stats = profiler.get_timing_stats()
        memory_stats = profiler.get_memory_stats()

        benchmark_result = BenchmarkResult(
            elapsed_seconds=timing_stats["elapsed_seconds"],
            samples_per_second=timing_stats["samples_per_second"],
            peak_memory_mb=memory_stats["peak_memory_mb"],
            memory_efficiency=memory_stats["memory_efficiency"],
            effective_sample_size=len(samples_array),  # For forward sampling, ESS = N
            ess_per_second=len(samples_array) / timing_stats["elapsed_seconds"],
            iterations_to_converge=None,  # N/A for forward sampling
            r_hat_final=1.0,  # N/A for forward sampling
            acceptance_rate=None,  # N/A for forward sampling
            num_divergences=None,  # N/A for forward sampling
        )

        return {
            "samples": samples_array,
            "chains": [samples_array],  # Single chain for forward sampling
            "diagnostics": {
                "method": "forward_sampling",
                "effective_sample_size": len(samples_array),
            },
            "benchmark_result": benchmark_result,
        }

    def run_mcmc(
        self,
        model: BenchmarkModel,
        chains: int = 4,
        warmup: int = 1000,
        samples: int = 1000,
        thin: int = 1,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run MCMC sampling with Aleator.

        Args:
            model: Benchmark model to run
            chains: Number of chains
            warmup: Warmup iterations
            samples: Sampling iterations
            thin: Thinning factor
            seed: Random seed
            **kwargs: Additional arguments

        Returns:
            Dictionary containing samples, diagnostics, and timing info

        """
        # Get Aleator model function
        aleator_model = model.aleator_implementation()

        # Create MCMC configuration
        config = self.aleator.create_mcmc_config(
            chains=chains,
            warmup=warmup,
            samples=samples,
            thin=thin,
            seed=seed,
        )

        # Profile the sampling
        total_samples = chains * samples // thin
        with PerformanceProfiler(total_samples) as profiler:
            # Run MCMC
            result = self.aleator.run_mcmc(aleator_model, config, **kwargs)

            # Update memory tracking
            profiler.update_peak_memory()

        # Extract results
        combined_samples = result.samples
        chain_samples = result.chains
        diagnostics = result.diagnostics

        # Convert to numpy arrays
        combined_samples_np = np.array(combined_samples)
        chain_samples_np = [np.array(chain) for chain in chain_samples]

        # Create benchmark result
        timing_stats = profiler.get_timing_stats()
        memory_stats = profiler.get_memory_stats()

        benchmark_result = BenchmarkResult(
            elapsed_seconds=timing_stats["elapsed_seconds"],
            samples_per_second=timing_stats["samples_per_second"],
            peak_memory_mb=memory_stats["peak_memory_mb"],
            memory_efficiency=memory_stats["memory_efficiency"],
            effective_sample_size=diagnostics.ess,
            ess_per_second=diagnostics.ess / timing_stats["elapsed_seconds"],
            iterations_to_converge=warmup,  # Approximate
            r_hat_final=diagnostics.r_hat,
            acceptance_rate=diagnostics.acceptance_rate,
            num_divergences=diagnostics.divergences,
        )

        return {
            "samples": combined_samples_np,
            "chains": chain_samples_np,
            "diagnostics": {
                "r_hat": diagnostics.r_hat,
                "ess": diagnostics.ess,
                "ess_per_second": diagnostics.ess_per_second,
                "acceptance_rate": diagnostics.acceptance_rate,
                "divergences": diagnostics.divergences,
                "is_converged": diagnostics.is_converged(),
                "warnings": diagnostics.warnings(),
            },
            "benchmark_result": benchmark_result,
            "result_object": result,  # For additional analysis
        }

    def create_context(self) -> Any:
        """Create a new Aleator context for manual model execution."""
        return self.aleator.Context()

    def create_normal_distribution(self, mean: float, std: float) -> Any:
        """Create a Normal distribution for manual model building."""
        return self.aleator.create_normal(mean, std)

    def run_manual_model(
        self,
        model_function: Any,
        num_samples: int = 1000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run a manually constructed model.

        This is useful for testing specific Aleator functionality
        that doesn't fit into the standard benchmark model framework.

        Args:
            model_function: Function that takes a Context and returns results
            num_samples: Number of samples
            seed: Random seed

        Returns:
            Dictionary containing results

        """
        samples = []
        traces = []

        # Profile the execution
        with PerformanceProfiler(num_samples) as profiler:
            for _ in range(num_samples):
                ctx = self.create_context()
                try:
                    result = model_function(ctx)
                    samples.append(result)
                    traces.append(ctx.get_trace())

                    # Update memory tracking periodically
                    if len(samples) % 100 == 0:
                        profiler.update_peak_memory()

                except Exception as e:
                    # Log the error but continue sampling
                    print(f"Warning: Sample {len(samples)} failed: {e}")
                    continue

        # Convert results
        samples_array = np.array(samples) if samples else np.array([])

        # Compute trace statistics
        if traces:
            log_probs = [trace.total_log_prob() for trace in traces]
            mean_log_prob = np.mean(log_probs)
            trace_lengths = [trace.len() for trace in traces]
            mean_trace_length = np.mean(trace_lengths)
        else:
            mean_log_prob = float("nan")
            mean_trace_length = 0

        # Create benchmark result
        timing_stats = profiler.get_timing_stats()
        memory_stats = profiler.get_memory_stats()

        benchmark_result = BenchmarkResult(
            elapsed_seconds=timing_stats["elapsed_seconds"],
            samples_per_second=timing_stats["samples_per_second"],
            peak_memory_mb=memory_stats["peak_memory_mb"],
            memory_efficiency=memory_stats["memory_efficiency"],
            effective_sample_size=len(samples_array),
            ess_per_second=len(samples_array) / timing_stats["elapsed_seconds"],
            iterations_to_converge=None,
            r_hat_final=1.0,
            acceptance_rate=None,
            num_divergences=None,
        )

        return {
            "samples": samples_array,
            "traces": traces,
            "diagnostics": {
                "mean_log_prob": mean_log_prob,
                "mean_trace_length": mean_trace_length,
                "success_rate": len(samples) / num_samples,
            },
            "benchmark_result": benchmark_result,
        }

    def check_installation(self) -> dict[str, str]:
        """Check Aleator installation and return version info."""
        try:
            version = getattr(self.aleator, "__version__", "unknown")

            # Test basic functionality
            self.create_context()
            self.create_normal_distribution(0.0, 1.0)

            return {
                "aleator_py_version": version,
                "context_creation": "ok",
                "distribution_creation": "ok",
                "status": "ok",
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
            }
