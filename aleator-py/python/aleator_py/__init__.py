"""Python bindings for Aleator probabilistic programming library."""

from ._aleator_py import (
    # Core
    Context,
    # ExecutionTrace,
    # TraceSite,
    # Distributions
    Normal,
    # Beta,
    # Bernoulli,
    # Categorical,
    # Gamma,
    # Uniform,
    # # Distribution factories
    # py_beta as beta,
    # py_bernoulli as bernoulli,
    # py_categorical as categorical,
    # py_gamma as gamma,
    # py_normal as normal,
    # py_uniform as uniform,
    # # MCMC
    # ChainDiagnostics,
    # MCMCConfig,
    # MCMCResult,
    # MetropolisHastings,
    # # Init methods
    # InitMethod,
    # from_prior,
    # from_value,
    # jittered,
    # # Context scope
    # scope,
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
