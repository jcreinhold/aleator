"""Python bindings for Aleator probabilistic programming library."""

from ._aleator_py import (
    Bernoulli,
    Beta,
    Categorical,
    # MCMC
    ChainDiagnostics,
    # Core
    Context,
    ExecutionTrace,
    Gamma,
    # Init methods
    InitMethod,
    MCMCConfig,
    MCMCResult,
    MetropolisHastings,
    # Distributions
    Normal,
    TraceSite,
    Uniform,
    bernoulli,
    # Distribution factories
    beta,
    categorical,
    forward_sample,
    from_prior,
    from_value,
    gamma,
    jittered,
    normal,
    # Context scope
    scope,
    uniform,
)

__version__ = "0.1.0"

__all__ = [
    # Core
    "Context",
    "ExecutionTrace",
    "TraceSite",
    # Distributions (classes)
    "Beta",
    "Bernoulli",
    "Categorical",
    "Gamma",
    "Normal",
    "Uniform",
    # Distribution factories
    "beta",
    "bernoulli",
    "categorical",
    "gamma",
    "normal",
    "uniform",
    # Sampling utilities
    "forward_sample",
    # MCMC
    "ChainDiagnostics",
    "InitMethod",
    "MCMCConfig",
    "MCMCResult",
    "MetropolisHastings",
    # Init methods
    "from_prior",
    "from_value",
    "jittered",
    # Context scope
    "scope",
    # Version
    "__version__",
]
