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
from aleator._aleator import (
    NUTS,
    SMC,
    Bernoulli,
    Beta,
    Categorical,
    ChainDiagnostics,
    Context,
    ExecutionTrace,
    FromPrior,
    FromValue,
    Gamma,
    InitMethod,
    Jittered,
    LazyProgram,
    MCMCConfig,
    # MCMCContext,  # No longer needed with callback API
    MCMCResult,
    MetropolisHastings,
    Normal,
    NUTSConfig,
    NUTSResults,
    ResamplingMethod,
    SMCConfig,
    SMCResult,
    TraceSite,
    Uniform,
    bernoulli,
    beta,
    categorical,
    from_prior,
    from_value,
    gamma,
    jittered,
    normal,
    scope,
    uniform,
)

# Import Python-only modules
from .recording_context import RecordingContext, ValidationError, validate_model
from .symbolic import Symbolic, SymbolicOp, ensure_symbolic, resolve_value, to_rust_value_spec

# Version information
try:
    from importlib.metadata import version

    __version__ = version("aleator")
except Exception:
    __version__ = "unknown"

__all__ = [
    # Contexts (from Rust)
    "Context",
    # "MCMCContext",  # No longer needed with callback API
    "scope",
    # Distributions (from Rust)
    "Normal",
    "Beta",
    "Uniform",
    "Gamma",
    "Bernoulli",
    "Categorical",
    # Distribution factories (from Rust)
    "normal",
    "beta",
    "uniform",
    "gamma",
    "bernoulli",
    "categorical",
    # MCMC (from Rust)
    "MetropolisHastings",
    "MCMCConfig",
    "MCMCResult",
    "ChainDiagnostics",
    # NUTS (from Rust)
    "NUTS",
    "NUTSConfig",
    "NUTSResults",
    # SMC (from Rust)
    "SMC",
    "SMCConfig",
    "SMCResult",
    "ResamplingMethod",
    # Trace (from Rust)
    "TraceSite",
    "ExecutionTrace",
    # Initialization (from Rust)
    "InitMethod",
    "FromPrior",
    "FromValue",
    "Jittered",
    "from_prior",
    "from_value",
    "jittered",
    # Lazy program (from Rust)
    "LazyProgram",
    # Python modules
    "RecordingContext",
    "ValidationError",
    "validate_model",
    "Symbolic",
    "SymbolicOp",
    "ensure_symbolic",
    "resolve_value",
    "to_rust_value_spec",
]
