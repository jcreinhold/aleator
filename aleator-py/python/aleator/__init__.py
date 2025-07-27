"""Python bindings for Aleator probabilistic programming library.

High-performance scalar-first probabilistic programming in Python.
Optimized for real-time inference and production workloads.
"""

from ._aleator import (
    Bernoulli,
    Beta,
    Categorical,
    ChainDiagnostics,
    # Core context and tracing
    Context,
    ExecutionTrace,
    FromPrior,
    FromValue,
    Gamma,
    # Initialization methods
    InitMethod,
    Jittered,
    MCMCConfig,
    MCMCResult,
    # MCMC sampling
    MetropolisHastings,
    # Distribution classes
    Normal,
    TraceSite,
    Uniform,
    bernoulli,
    beta,
    categorical,
    from_prior,
    from_value,
    gamma,
    jittered,
    # Distribution factory functions
    normal,
    scope,
    uniform,
)

__version__ = "0.1.0"

__all__ = [
    # Core context and tracing
    "Context",
    "ExecutionTrace",
    "TraceSite",
    "scope",
    # Distribution classes
    "Normal",
    "Beta",
    "Uniform",
    "Gamma",
    "Bernoulli",
    "Categorical",
    # Distribution factory functions
    "normal",
    "beta",
    "uniform",
    "gamma",
    "bernoulli",
    "categorical",
    # MCMC sampling
    "MetropolisHastings",
    "MCMCConfig",
    "MCMCResult",
    "ChainDiagnostics",
    # Initialization methods
    "InitMethod",
    "FromPrior",
    "FromValue",
    "Jittered",
    "from_prior",
    "from_value",
    "jittered",
    # Version
    "__version__",
]
