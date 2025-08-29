"""Aleator: Deep API for probabilistic programming.

This module provides a minimal, powerful interface for probabilistic programming
with only the essential components exposed.

Example:
    Simple Bayesian inference::

        import aleator

        # Define model using callback functions
        def model(sample, observe):
            theta = sample("theta", aleator.beta(2, 2))
            for i in range(10):
                observe(f"obs_{i}", aleator.bernoulli(theta), data[i])
            return theta

        # Run inference
        result = aleator.mcmc(model, samples=2000)
        print(f"Posterior mean: {result.samples.mean():.3f}")

        # Or use NUTS with same callback interface
        result = aleator.nuts(model, samples=2000)

"""

from importlib.metadata import version

# Import only the deep API from the Rust extension
from aleator._aleator import (
    bernoulli,
    beta,
    categorical,
    gamma,
    # Sampling functions (exposed)
    mcmc,
    # Distribution factories (exposed)
    normal,
    nuts,
    # Scope function (exposed)
    scope,
    smc,
    uniform,
)

# All functionality now provided by Rust extension

# Version information
__version__ = version("aleator")

# DEEP API: Only 10 functions, unified interface
__all__ = [
    # Distribution factories (6)
    "normal",
    "beta",
    "uniform",
    "gamma",
    "bernoulli",
    "categorical",
    # Sampling functions (3)
    "mcmc",
    "nuts",
    "smc",
    # Scope helper (1)
    "scope",
]
