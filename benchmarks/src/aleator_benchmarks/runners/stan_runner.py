"""Stan model execution via CmdStanPy."""

from typing import Any

import cmdstanpy
import numpy as np

from ..models.base import BenchmarkModel
from ..performance import BenchmarkResult, PerformanceProfiler


class StanRunner:
    """Execute Stan models and collect results."""

    def __init__(self, cmdstan_path: str | None = None) -> None:
        """Initialize Stan runner.

        Args:
            cmdstan_path: Path to CmdStan installation. If None, uses default.

        """
        if cmdstan_path:
            cmdstanpy.set_cmdstan_path(cmdstan_path)

        # Verify Stan installation
        try:
            cmdstanpy.cmdstan_path()
        except Exception as e:
            raise RuntimeError("CmdStan not found. Please install with: python -m cmdstanpy.install_cmdstan") from e

    def compile_model(self, model: BenchmarkModel) -> cmdstanpy.CmdStanModel:
        """Compile a Stan model."""
        stan_file = model.stan_file()
        if not stan_file.exists():
            raise FileNotFoundError(f"Stan file not found: {stan_file}")

        # Compile the model
        stan_model = cmdstanpy.CmdStanModel(stan_file=str(stan_file))
        return stan_model

    def run_sampling(
        self,
        model: BenchmarkModel,
        chains: int = 4,
        iter_warmup: int = 1000,
        iter_sampling: int = 1000,
        thin: int = 1,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run MCMC sampling with Stan.

        Args:
            model: Benchmark model to run
            chains: Number of chains
            iter_warmup: Warmup iterations
            iter_sampling: Sampling iterations
            thin: Thinning factor
            seed: Random seed
            **kwargs: Additional arguments for Stan

        Returns:
            Dictionary containing samples, diagnostics, and timing info

        """
        # Compile model
        stan_model = self.compile_model(model)

        # Prepare data
        data = model.data_for_stan()

        # Profile the sampling
        total_samples = chains * iter_sampling // thin
        with PerformanceProfiler(total_samples) as profiler:
            # Run sampling
            fit = stan_model.sample(
                data=data,
                chains=chains,
                parallel_chains=min(chains, 4),  # Reasonable parallel limit
                iter_warmup=iter_warmup,
                iter_sampling=iter_sampling,
                thin=thin,
                seed=seed,
                show_progress=False,
                **kwargs,
            )

            # Update memory tracking
            profiler.update_peak_memory()

        # Extract results
        stan_variables = fit.stan_variables()

        # Get expected parameter names from model
        expected_params = model.expected_parameters()

        # Create properly formatted sample dictionary matching Aleator format
        formatted_samples = {}

        if expected_params:
            # Use expected parameter names
            for param_name in expected_params:
                if param_name in stan_variables:
                    # Stan returns samples as (chains, samples) or flattened
                    param_samples = stan_variables[param_name]
                    if param_samples.ndim > 1:
                        # Flatten if multi-dimensional (chains x samples)
                        formatted_samples[param_name] = param_samples.flatten()
                    else:
                        formatted_samples[param_name] = param_samples
                else:
                    # Parameter not found, create empty array
                    formatted_samples[param_name] = np.array([])
        # No expected parameters specified, use first available parameter
        elif stan_variables:
            first_key = next(iter(stan_variables.keys()))
            param_samples = stan_variables[first_key]
            if param_samples.ndim > 1:
                formatted_samples["theta"] = param_samples.flatten()
            else:
                formatted_samples["theta"] = param_samples
        else:
            formatted_samples["theta"] = np.array([])

        # Get primary parameter for chain extraction and diagnostics
        primary_param = expected_params[0] if expected_params else "theta"
        combined_samples = formatted_samples.get(primary_param, np.array([]))

        # Extract chains for diagnostics
        param_chains = []
        if expected_params and expected_params[0] in stan_variables:
            param_samples = stan_variables[expected_params[0]]
            if param_samples.ndim == 2:  # (chains, samples)
                param_chains = [param_samples[i] for i in range(param_samples.shape[0])]
            else:  # Flattened
                # Reconstruct chains
                samples_per_chain = len(param_samples) // chains
                param_chains = [
                    param_samples[i * samples_per_chain : (i + 1) * samples_per_chain] for i in range(chains)
                ]

        # Get Stan's built-in diagnostics
        try:
            summary_df = fit.summary()
            if expected_params and expected_params[0] in summary_df.index:
                param_row = summary_df.loc[expected_params[0]]
                r_hat = param_row.get("R_hat", None)
                ess_bulk = param_row.get("ESS_bulk", None)
                ess_tail = param_row.get("ESS_tail", None)
            else:
                r_hat = ess_bulk = ess_tail = None
        except Exception:
            r_hat = ess_bulk = ess_tail = None

        # Get divergences and other HMC diagnostics
        try:
            diagnose_result = fit.diagnose()
            if isinstance(diagnose_result, dict):
                divergences = diagnose_result.get("divergences", 0)
                max_treedepth = diagnose_result.get("max_treedepth", 0)
                low_ebfmi = diagnose_result.get("low_ebfmi", 0)
            else:
                divergences = max_treedepth = low_ebfmi = 0
        except Exception:
            divergences = max_treedepth = low_ebfmi = 0

        # Create benchmark result
        benchmark_result = BenchmarkResult(
            elapsed_seconds=profiler.get_timing_stats()["elapsed_seconds"],
            samples_per_second=profiler.get_timing_stats()["samples_per_second"],
            peak_memory_mb=profiler.get_memory_stats()["peak_memory_mb"],
            memory_efficiency=profiler.get_memory_stats()["memory_efficiency"],
            effective_sample_size=ess_bulk or len(combined_samples),
            ess_per_second=(ess_bulk or len(combined_samples)) / profiler.get_timing_stats()["elapsed_seconds"],
            iterations_to_converge=iter_warmup,  # Approximate
            r_hat_final=r_hat or 1.0,
            acceptance_rate=None,  # Stan doesn't directly expose this
            num_divergences=divergences,
        )

        return {
            "samples": formatted_samples,
            "chains": param_chains,
            "all_samples": formatted_samples,
            "diagnostics": {
                "r_hat": r_hat,
                "ess_bulk": ess_bulk,
                "ess_tail": ess_tail,
                "divergences": divergences,
                "max_treedepth": max_treedepth,
                "low_ebfmi": low_ebfmi,
            },
            "benchmark_result": benchmark_result,
            "fit_object": fit,  # For additional analysis
        }

    def run_optimization(
        self,
        model: BenchmarkModel,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run MAP optimization with Stan.

        Args:
            model: Benchmark model to run
            seed: Random seed
            **kwargs: Additional arguments for Stan

        Returns:
            Dictionary containing MAP estimates

        """
        # Compile model
        stan_model = self.compile_model(model)

        # Prepare data
        data = model.data_for_stan()

        # Run optimization
        fit = stan_model.optimize(
            data=data,
            seed=seed,
            **kwargs,
        )

        return {
            "estimates": fit.stan_variables(),
            "fit_object": fit,
        }

    def check_installation(self) -> dict[str, str]:
        """Check Stan installation and return version info."""
        try:
            cmdstan_path = cmdstanpy.cmdstan_path()
            cmdstan_version = cmdstanpy.cmdstan_version()

            return {
                "cmdstan_path": str(cmdstan_path),
                "cmdstan_version": str(cmdstan_version) if cmdstan_version else "unknown",
                "cmdstanpy_version": getattr(cmdstanpy, "__version__", "unknown"),
                "status": "ok",
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
            }
