"""Python bindings for Aleator probabilistic programming library."""

from ._aleator_py import (
    # Burn backend
    AutodiffScalar,
    Bernoulli,
    Beta,
    Categorical,
    # MCMC
    ChainDiagnostics,
    # Core
    Context,
    ExecutionTrace,
    Gamma,
    Gradients,
    # Init methods
    InitMethod,
    MCMCConfig,
    MCMCResult,
    MetropolisHastings,
    # Backend
    NativeBackend,
    # Distributions
    Normal,
    TraceSite,
    Uniform,
    backward,
    bernoulli,
    # Distribution factories
    beta,
    categorical,
    forward_sample,
    from_prior,
    from_value,
    gamma,
    is_burn_backend_available,
    jittered,
    normal,
    # Context scope
    scope,
    uniform,
)

__version__ = "0.1.0"

__all__ = [
    # Backend
    "NativeBackend",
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
    # Burn backend
    "AutodiffScalar",
    "Gradients",
    "backward",
    "is_burn_backend_available",
    # Version
    "__version__",
]
