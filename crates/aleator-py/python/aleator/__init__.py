"""Aleator: High-performance probabilistic programming for Python.

This module provides efficient implementations of Sequential Monte Carlo (SMC)
and Markov Chain Monte Carlo (MCMC) algorithms with a scalar-first design
for optimal performance.

Example:
    Basic MCMC sampling::

        import aleator

        # Define a model
        def model(ctx):
            # Prior
            theta = ctx.sample("theta", aleator.beta(2, 2))

            # Likelihood
            for i in range(10):
                ctx.observe(f"obs_{i}", aleator.bernoulli(theta), data[i])

            return theta

        # Run MCMC
        sampler = aleator.MetropolisHastings(step_size=0.1)
        config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000)
        result = sampler.sample(model, config)

        print(f"Posterior mean: {result.samples.mean():.3f}")

"""

# Import everything from the compiled extension module
# ruff: noqa: F403 F405
from aleator._aleator import *

# Version information
try:
    from importlib.metadata import version

    __version__ = version("aleator")
except Exception:
    __version__ = "0.1.0"

__all__ = [
    # Contexts
    "Context",
    "MCMCContext",
    "SMCContext",
    "scope",
    # Distributions
    "Normal",
    "Beta",
    "Uniform",
    "Gamma",
    "Bernoulli",
    "Categorical",
    # Distribution factories
    "normal",
    "beta",
    "uniform",
    "gamma",
    "bernoulli",
    "categorical",
    # MCMC
    "MetropolisHastings",
    "MCMCConfig",
    "MCMCResult",
    "ChainDiagnostics",
    # NUTS
    "NUTS",
    "NUTSResults",
    "RecordingContext",
    "TrackedValue",
    # SMC
    "SMC",
    "SMCConfig",
    "SMCResult",
    "ResamplingMethod",
    # Trace
    "TraceSite",
    "ExecutionTrace",
    # Initialization
    "InitMethod",
    "FromPrior",
    "FromValue",
    "Jittered",
    "from_prior",
    "from_value",
    "jittered",
]
