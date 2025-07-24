"""Python bindings for Aleator probabilistic programming library."""

from ._aleator_py import (
    # Burn backend
    AutodiffScalar,
    BackendContext,
    Bernoulli,
    Beta,
    BurnBackend,
    Categorical,
    # MCMC
    ChainDiagnostics,
    # Core
    Context,
    ContextGeneric,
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
    NormalGeneric,
    TraceSite,
    Uniform,
    backend_context,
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
    normal_generic,
    # Context scope
    scope,
    uniform,
)

# Try to import HMC types if burn-backend is available
try:
    from ._aleator_py import HMC, HMCConfig
    _HMC_AVAILABLE = True
except ImportError:
    _HMC_AVAILABLE = False

__version__ = "0.1.0"

__all__ = [
    # Backend
    "NativeBackend",
    "BurnBackend",
    "BackendContext",
    "backend_context",
    # Core
    "Context",
    "ContextGeneric",
    "ExecutionTrace",
    "TraceSite",
    # Distributions (classes)
    "Beta",
    "Bernoulli",
    "Categorical",
    "Gamma",
    "Normal",
    "NormalGeneric",
    "Uniform",
    # Distribution factories
    "beta",
    "bernoulli",
    "categorical",
    "gamma",
    "normal",
    "normal_generic",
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

# Add HMC to __all__ if available
if _HMC_AVAILABLE:
    __all__.extend(["HMC", "HMCConfig"])
