"""Python bindings for Aleator probabilistic programming library."""

from ._aleator import (
    # HMC
    HMC,
    # Burn backend
    AutodiffScalar,
    BackendContext,
    Bernoulli,
    Beta,
    BurnBackend,
    Categorical,
    ChainDiagnostics,
    # Core
    Context,
    ExecutionTrace,
    FromPrior,
    FromValue,
    Gamma,
    Gradients,
    HMCConfig,
    # Init methods
    InitMethod,
    Jittered,
    MCMCConfig,
    MCMCResult,
    # MCMC
    MetropolisHastings,
    # Backend
    NativeBackend,
    # Distributions (classes)
    Normal,
    TraceSite,
    Uniform,
    backend_context,
    backward,
    bernoulli,
    beta,
    categorical,
    from_prior,
    from_value,
    gamma,
    jittered,
    # Distribution factories
    normal,
    # Context scope
    scope,
    uniform,
)

__version__ = "0.1.0"

__all__ = [
    # Backend
    "NativeBackend",
    "BurnBackend",
    "BackendContext",
    "backend_context",
    # Core
    "Context",
    "ExecutionTrace",
    "TraceSite",
    # Distributions (classes)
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
    # Init methods
    "InitMethod",
    "FromPrior",
    "FromValue",
    "Jittered",
    "from_prior",
    "from_value",
    "jittered",
    # Context scope
    "scope",
    # Burn backend
    "AutodiffScalar",
    "Gradients",
    "backward",
    # HMC
    "HMC",
    "HMCConfig",
    # Version
    "__version__",
]
