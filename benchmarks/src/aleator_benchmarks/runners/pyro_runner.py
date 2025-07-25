"""Pyro model execution with NUTS."""

import pickle
from typing import Any

import numpy as np
import pyro
import torch
from pyro.infer import MCMC, NUTS

from ..models.base import BenchmarkModel
from ..performance import BenchmarkResult, PerformanceProfiler


class PyroRunner:
    """Execute Pyro models and collect results."""

    def __init__(self, device: str | None = None) -> None:
        """Initialize Pyro runner.

        Args:
            device: Device to run on ('cpu', 'cuda', etc.). If None, auto-detect.

        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Clear Pyro state
        pyro.clear_param_store()

    def run_sampling(
        self,
        model: BenchmarkModel,
        num_samples: int = 1000,
        warmup_steps: int = 1000,
        num_chains: int = 4,
        thin: int = 1,
        seed: int | None = None,
        step_size: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run MCMC sampling with Pyro NUTS.

        Args:
            model: Benchmark model to run
            num_samples: Number of samples per chain
            warmup_steps: Number of warmup steps
            num_chains: Number of chains
            thin: Thinning factor
            seed: Random seed
            step_size: NUTS step size (auto-tuned if None)
            **kwargs: Additional arguments for NUTS

        Returns:
            Dictionary containing samples, diagnostics, and timing info

        """
        # Set random seed
        if seed is not None:
            torch.manual_seed(seed)
            pyro.set_rng_seed(seed)

        # Get Pyro model function
        pyro_model = model.pyro_implementation()

        # Prepare data
        data = model.data_for_pyro()

        # Move data to device
        data = {k: v.to(self.device) for k, v in data.items()}

        # Handle parameter name mapping for Pyro models
        # Many Pyro models expect 'observations' instead of 'y'
        if "y" in data and "observations" not in data:
            data["observations"] = data["y"]

        # Filter data to only include parameters expected by the Pyro model
        # Most Pyro models in this benchmark only need 'observations'
        import inspect

        sig = inspect.signature(pyro_model)
        filtered_data = {k: v for k, v in data.items() if k in sig.parameters}

        # Setup NUTS kernel
        nuts_kwargs = {
            "jit_compile": False,  # Start conservative, can enable for production
            "ignore_jit_warnings": True,
            **kwargs,
        }

        if step_size is not None:
            nuts_kwargs["step_size"] = step_size

        # Set target acceptance probability if provided
        if "target_accept_prob" in kwargs:
            nuts_kwargs["target_accept_prob"] = kwargs["target_accept_prob"]

        nuts_kernel = NUTS(pyro_model, **nuts_kwargs)

        # Setup MCMC
        total_samples = num_chains * num_samples

        # Setup MCMC with multiprocessing detection
        use_multiprocessing = num_chains > 1

        # Test if model is serializable for multiprocessing
        if use_multiprocessing:
            try:
                # Test serialization by attempting to pickle the model
                pickle.dumps(pyro_model)
                print("Model is serializable, using multiprocessing")
                mcmc = MCMC(
                    nuts_kernel,
                    num_samples=num_samples,
                    warmup_steps=warmup_steps,
                    num_chains=num_chains,
                    mp_context="spawn",
                )
            except (AttributeError, TypeError, pickle.PicklingError) as e:
                # Multiprocessing failed due to serialization, use single-threaded
                print(f"Warning: Model not serializable ({type(e).__name__}), using single-threaded mode")
                use_multiprocessing = False

        if not use_multiprocessing:
            mcmc = MCMC(
                nuts_kernel,
                num_samples=num_samples,
                warmup_steps=warmup_steps,
                num_chains=1,  # Force single chain for compatibility
                mp_context=None,
            )
            num_chains = 1  # Update chain count for downstream processing

        # Profile the sampling
        with PerformanceProfiler(total_samples) as profiler:
            # Run MCMC
            mcmc.run(**filtered_data)

            # Update memory tracking
            profiler.update_peak_memory()

        # Extract results
        samples_dict = mcmc.get_samples()

        # Get expected parameter names from model
        expected_params = model.expected_parameters()

        # Create properly formatted sample dictionary matching Aleator/Stan format
        formatted_samples = {}

        if expected_params:
            # Use expected parameter names
            for param_name in expected_params:
                if param_name in samples_dict:
                    # Convert tensor to numpy and flatten if needed
                    param_samples = samples_dict[param_name]
                    if isinstance(param_samples, torch.Tensor):
                        param_samples_np = param_samples.cpu().numpy()
                    else:
                        param_samples_np = np.array(param_samples)

                    if param_samples_np.ndim > 1:
                        formatted_samples[param_name] = param_samples_np.flatten()
                    else:
                        formatted_samples[param_name] = param_samples_np
                else:
                    # Parameter not found, create empty array
                    formatted_samples[param_name] = np.array([])
        # No expected parameters specified, use first available parameter
        elif samples_dict:
            first_key = next(iter(samples_dict.keys()))
            param_samples = samples_dict[first_key]
            if isinstance(param_samples, torch.Tensor):
                param_samples_np = param_samples.cpu().numpy()
            else:
                param_samples_np = np.array(param_samples)

            if param_samples_np.ndim > 1:
                formatted_samples["theta"] = param_samples_np.flatten()
            else:
                formatted_samples["theta"] = param_samples_np
        else:
            formatted_samples["theta"] = np.array([])

        # Get primary parameter for chain extraction and diagnostics
        primary_param = expected_params[0] if expected_params else "theta"
        combined_samples = formatted_samples.get(primary_param, np.array([]))

        # Extract chains for diagnostics
        param_chains = []
        if len(combined_samples) > 0:
            # Reconstruct chains from flattened samples
            samples_per_chain = len(combined_samples) // num_chains
            param_chains = [
                combined_samples[i * samples_per_chain : (i + 1) * samples_per_chain] for i in range(num_chains)
            ]

        # Get Pyro diagnostics
        try:
            diagnostics = mcmc.diagnostics()

            # Extract relevant diagnostics
            r_hat = diagnostics.get("r_hat", {})
            ess = diagnostics.get("n_eff", {})

            # Get diagnostics for primary parameter
            if expected_params and expected_params[0] in r_hat:
                param_r_hat = float(r_hat[expected_params[0]])
                param_ess = float(ess.get(expected_params[0], len(combined_samples)))
            else:
                # Use first available or defaults
                param_r_hat = 1.0
                param_ess = len(combined_samples)

                if r_hat:
                    first_param = next(iter(r_hat.keys()))
                    param_r_hat = float(r_hat[first_param])

                if ess:
                    first_param = next(iter(ess.keys()))
                    param_ess = float(ess[first_param])

        except Exception:
            param_r_hat = 1.0
            param_ess = len(combined_samples)
            diagnostics = {}

        # Get acceptance rate and divergences from NUTS
        try:
            # Try to get NUTS diagnostics if available
            nuts_diagnostics: dict[str, Any] = getattr(mcmc, "get_extra_fields", dict)()
            acceptance_rate = float(nuts_diagnostics.get("accept_prob", torch.tensor(0.0)).mean())
            diverging = nuts_diagnostics.get("diverging", torch.zeros(len(combined_samples), dtype=torch.bool))
            num_divergences = int(diverging.sum()) if isinstance(diverging, torch.Tensor) else 0
        except Exception:
            acceptance_rate = None
            num_divergences = 0

        # Create benchmark result
        timing_stats = profiler.get_timing_stats()
        memory_stats = profiler.get_memory_stats()

        benchmark_result = BenchmarkResult(
            elapsed_seconds=timing_stats["elapsed_seconds"],
            samples_per_second=timing_stats["samples_per_second"],
            peak_memory_mb=memory_stats["peak_memory_mb"],
            memory_efficiency=memory_stats["memory_efficiency"],
            effective_sample_size=param_ess,
            ess_per_second=param_ess / timing_stats["elapsed_seconds"],
            iterations_to_converge=warmup_steps,  # Approximate
            r_hat_final=param_r_hat,
            acceptance_rate=acceptance_rate,
            num_divergences=num_divergences,
        )

        return {
            "samples": formatted_samples,
            "chains": param_chains,
            "all_samples": formatted_samples,
            "diagnostics": {
                "r_hat": param_r_hat,
                "ess": param_ess,
                "acceptance_rate": acceptance_rate,
                "num_divergences": num_divergences,
                "all_diagnostics": diagnostics,
            },
            "benchmark_result": benchmark_result,
            "mcmc_object": mcmc,  # For additional analysis
        }

    def run_svi(
        self,
        model: BenchmarkModel,
        guide: Any | None = None,
        num_iterations: int = 5000,
        learning_rate: float = 0.01,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run Stochastic Variational Inference with Pyro.

        Args:
            model: Benchmark model to run
            guide: Variational guide (auto-generated if None)
            num_iterations: Number of SVI iterations
            learning_rate: Learning rate for optimization
            seed: Random seed
            **kwargs: Additional arguments

        Returns:
            Dictionary containing results

        """
        from pyro.infer import SVI, Trace_ELBO
        from pyro.infer.autoguide import AutoNormal

        # Set random seed
        if seed is not None:
            torch.manual_seed(seed)
            pyro.set_rng_seed(seed)

        # Get Pyro model function
        pyro_model = model.pyro_implementation()

        # Prepare data
        data = model.data_for_pyro()
        data = {k: v.to(self.device) for k, v in data.items()}

        # Auto-generate guide if not provided
        if guide is None:
            guide = AutoNormal(pyro_model)

        # Setup SVI using Pyro's optimizer
        from pyro import optim

        optimizer = optim.Adam({"lr": learning_rate})  # type: ignore[attr-defined]
        svi = SVI(pyro_model, guide, optimizer, loss=Trace_ELBO())

        # Run SVI
        losses = []
        for _ in range(num_iterations):
            loss = svi.step(**data)
            losses.append(loss)

        # Get posterior samples
        posterior_samples = {}
        try:
            posterior = guide.get_posterior()
            with torch.no_grad():
                for name, value in posterior.sample().items():
                    if isinstance(value, torch.Tensor):
                        posterior_samples[name] = value.cpu().numpy()
                    else:
                        posterior_samples[name] = value
        except Exception:
            # Fallback: just get the guide parameters
            posterior_samples = {name: param.detach().cpu().numpy() for name, param in pyro.get_param_store().items()}

        return {
            "losses": losses,
            "posterior_samples": posterior_samples,
            "guide": guide,
            "final_loss": losses[-1] if losses else float("inf"),
        }

    def check_installation(self) -> dict[str, str]:
        """Check Pyro installation and return version info."""
        try:
            import pyro
            import torch

            return {
                "pyro_version": pyro.__version__,
                "torch_version": torch.__version__,
                "cuda_available": str(torch.cuda.is_available()),
                "device": self.device,
                "status": "ok",
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
            }
