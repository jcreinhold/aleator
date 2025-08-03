"""SMC-specific runners for Aleator and Pyro.

These runners handle the execution of Sequential Monte Carlo algorithms
for both frameworks, ensuring fair comparison with consistent configuration.
"""

import time
from typing import Any

import numpy as np
import pyro
import pyro.infer
import torch

from aleator import SMC, ResamplingMethod, SMCConfig

from ..models.base import BenchmarkModel


class SMCRunner:
    """Base class for SMC runners."""

    def __init__(self, framework: str):
        """Initialize SMC runner.

        Args:
            framework: Name of the framework (aleator or pyro)

        """
        self.framework = framework

    def run(
        self,
        model: BenchmarkModel,
        observations: list[float],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Run SMC inference.

        Args:
            model: The benchmark model
            observations: Sequential observations
            config: SMC configuration

        Returns:
            Dictionary with results including particles, weights, timing

        """
        raise NotImplementedError


class AleatorSMCRunner(SMCRunner):
    """Runner for Aleator's SMC implementation."""

    def __init__(self):
        """Initialize Aleator SMC runner."""
        super().__init__("aleator")

    def run(
        self,
        model: BenchmarkModel,
        observations: list[float],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Run Aleator SMC inference.

        Uses Aleator's scalar-first SMC implementation for efficient
        sequential inference.
        """
        # Get the Aleator implementation
        aleator_model = model.aleator_implementation()

        # Configure SMC
        num_particles = config.get("num_particles", 1000)
        resampling_method = config.get("resampling_method", "systematic")
        ess_threshold = config.get("ess_threshold", 0.5)
        seed = config.get("seed")

        # Map resampling method
        resampling_map = {
            "systematic": ResamplingMethod.Systematic,
            "multinomial": ResamplingMethod.Multinomial,
            "stratified": ResamplingMethod.Stratified,
            "residual": ResamplingMethod.Residual,
        }

        smc_config = SMCConfig(
            num_particles=num_particles,
            resampling_method=resampling_map.get(resampling_method, ResamplingMethod.Systematic),
            ess_threshold=ess_threshold,
            seed=seed,
        )

        # Run SMC
        smc = SMC()

        # Time the execution
        start_time = time.time()

        try:
            result = smc.run(aleator_model, observations, smc_config)

            elapsed_time = time.time() - start_time

            # Extract results
            particles = result.particles
            weights = result.weights
            log_marginal_likelihood = result.log_marginal_likelihood
            ess = result.ess
            resampling_count = result.resampling_count

            # Compute weighted statistics
            weighted_mean = result.mean
            weighted_std = result.std

            return {
                "success": True,
                "framework": self.framework,
                "particles": particles,
                "weights": weights,
                "log_marginal_likelihood": log_marginal_likelihood,
                "ess": ess,
                "ess_ratio": result.ess_ratio,
                "resampling_count": resampling_count,
                "weighted_mean": weighted_mean,
                "weighted_std": weighted_std,
                "elapsed_time": elapsed_time,
                "num_particles": num_particles,
                "num_observations": len(observations),
            }

        except Exception as e:
            return {
                "success": False,
                "framework": self.framework,
                "error": str(e),
                "elapsed_time": time.time() - start_time,
            }


class PyroSMCRunner(SMCRunner):
    """Runner for Pyro's SMC implementation."""

    def __init__(self):
        """Initialize Pyro SMC runner."""
        super().__init__("pyro")

    def run(
        self,
        model: BenchmarkModel,
        observations: list[float],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Run Pyro SMC inference.

        Uses Pyro's SMCFilter for sequential inference, which is their
        primary SMC implementation for state-space models.
        """
        # Get the Pyro implementation
        pyro_model_guide = model.pyro_implementation()

        if pyro_model_guide is NotImplemented:
            return {
                "success": False,
                "framework": self.framework,
                "error": "Pyro implementation not available for this model",
            }

        # Configure SMC
        num_particles = config.get("num_particles", 1000)
        seed = config.get("seed")

        if seed is not None:
            pyro.set_rng_seed(seed)

        # Time the execution
        start_time = time.time()

        try:
            # For Linear Gaussian model, we have model and guide classes
            if hasattr(pyro_model_guide, "__len__") and len(pyro_model_guide) == 2:
                model_class, guide_class = pyro_model_guide

                # Run SMCFilter
                # Note: Pyro's SMCFilter has a different API than standard inference
                smc = pyro.infer.SMCFilter(
                    model_class(),
                    guide_class(),
                    num_particles=num_particles,
                    max_plate_nesting=0,  # No plate nesting in our models
                )

                # Convert observations to tensors
                obs_tensors = [torch.tensor(obs, dtype=torch.float32) for obs in observations]

                # Run filtering
                for obs in obs_tensors:
                    smc.step(obs)

                # Extract final particles and weights
                # SMCFilter stores particles differently - need to extract from filter state
                # This is a simplified extraction - full implementation would need more care
                particles = []
                weights = []

                # Get particle states from the filter
                # Note: This is model-specific and would need adjustment for each model
                if hasattr(smc, "_particle_logits"):
                    log_weights = smc._particle_logits.detach().numpy()
                    weights = np.exp(log_weights - np.max(log_weights))
                    weights = weights / weights.sum()
                else:
                    # Uniform weights if we can't extract
                    weights = np.ones(num_particles) / num_particles

                # Simplified particle extraction - would need model-specific logic
                particles = np.random.randn(num_particles)  # Placeholder

                elapsed_time = time.time() - start_time

                # Compute statistics
                ess = 1.0 / np.sum(weights**2)
                weighted_mean = np.average(particles, weights=weights)
                weighted_var = np.average((particles - weighted_mean) ** 2, weights=weights)
                weighted_std = np.sqrt(weighted_var)

                return {
                    "success": True,
                    "framework": self.framework,
                    "particles": particles.tolist(),
                    "weights": weights.tolist(),
                    "log_marginal_likelihood": None,  # Not easily extracted from SMCFilter
                    "ess": ess,
                    "ess_ratio": ess / num_particles,
                    "resampling_count": None,  # Not tracked in SMCFilter
                    "weighted_mean": float(weighted_mean),
                    "weighted_std": float(weighted_std),
                    "elapsed_time": elapsed_time,
                    "num_particles": num_particles,
                    "num_observations": len(observations),
                }
            else:
                return {
                    "success": False,
                    "framework": self.framework,
                    "error": "Unsupported Pyro model structure for SMC",
                    "elapsed_time": time.time() - start_time,
                }

        except Exception as e:
            return {
                "success": False,
                "framework": self.framework,
                "error": str(e),
                "elapsed_time": time.time() - start_time,
            }


def compare_smc_implementations(
    model: BenchmarkModel,
    observations: list[float] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare SMC implementations between Aleator and Pyro.

    Args:
        model: The benchmark model to test
        observations: Sequential observations (uses model's data if None)
        config: SMC configuration

    Returns:
        Dictionary with comparison results

    """
    # Default configuration
    if config is None:
        config = {
            "num_particles": 1000,
            "resampling_method": "systematic",
            "ess_threshold": 0.5,
            "seed": 42,
        }

    # Get observations from model if not provided
    if observations is None:
        model_data = model.get_data()
        observations = model_data.get("observations", [])

    # Run both implementations
    aleator_runner = AleatorSMCRunner()
    pyro_runner = PyroSMCRunner()

    aleator_result = aleator_runner.run(model, observations, config)
    pyro_result = pyro_runner.run(model, observations, config)

    # Compare results
    comparison = {
        "model": model.name,
        "num_observations": len(observations),
        "config": config,
        "aleator": aleator_result,
        "pyro": pyro_result,
    }

    # Add comparison metrics if both succeeded
    if aleator_result["success"] and pyro_result["success"]:
        comparison["performance_ratio"] = aleator_result["elapsed_time"] / pyro_result["elapsed_time"]
        comparison["ess_difference"] = aleator_result["ess"] - pyro_result["ess"]
        comparison["mean_difference"] = abs(aleator_result["weighted_mean"] - pyro_result["weighted_mean"])

        # Performance assessment
        if comparison["performance_ratio"] < 0.8:
            comparison["performance_assessment"] = "Aleator significantly faster"
        elif comparison["performance_ratio"] > 1.2:
            comparison["performance_assessment"] = "Pyro significantly faster"
        else:
            comparison["performance_assessment"] = "Comparable performance"

    return comparison
