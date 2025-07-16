"""Python bindings for Aleator probabilistic programming library."""

from ._aleator_py import (
    # Core
    Context,
    ExecutionTrace,
    TraceSite,
    
    # Distributions
    Beta,
    Bernoulli,
    Categorical,
    Gamma,
    Normal,
    Uniform,
    
    # Distribution factories
    beta,
    bernoulli,
    categorical,
    gamma,
    normal,
    uniform,
    
    # MCMC
    ChainDiagnostics,
    InitMethod,
    MCMCConfig,
    MCMCResult,
    MetropolisHastings,
    
    # Init methods
    from_prior,
    from_value,
    jittered,
    
    # Functions
    forward_sample,
    
    # Version
    __version__,
)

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
    
    # Functions
    "forward_sample",
    
    # Version
    "__version__",
]