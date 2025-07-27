"""Type stubs for Aleator Python bindings - scalar-first probabilistic programming.

High-performance probabilistic programming focused on scalar operations.
Optimized for real-time inference and production workloads.
"""

from collections.abc import Callable
from typing import Any

# Distribution types

class Normal:
    """Normal (Gaussian) distribution."""

    def __init__(self, mean: float, std: float) -> None: ...
    @property
    def mean(self) -> float: ...
    @property
    def std(self) -> float: ...
    def sample(self, *, seed: int | None = None) -> float:
        """Sample a value from the distribution."""

    def log_prob(self, value: float) -> float:
        """Compute log probability of a value."""

    def __repr__(self) -> str: ...

class Beta:
    """Beta distribution on [0, 1]."""

    def __init__(self, alpha: float, beta: float) -> None: ...
    @property
    def alpha(self) -> float: ...
    @property
    def beta(self) -> float: ...
    def sample(self, *, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Uniform:
    """Uniform distribution on [low, high)."""

    def __init__(self, low: float, high: float) -> None: ...
    @property
    def low(self) -> float: ...
    @property
    def high(self) -> float: ...
    def sample(self, *, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Gamma:
    """Gamma distribution for positive values."""

    def __init__(self, shape: float, rate: float) -> None: ...
    @property
    def shape(self) -> float: ...
    @property
    def rate(self) -> float: ...
    def sample(self, *, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Bernoulli:
    """Bernoulli distribution for binary outcomes."""

    def __init__(self, p: float) -> None: ...
    @property
    def p(self) -> float: ...
    def sample(self, *, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Categorical:
    """Categorical distribution over K categories."""

    def __init__(self, probs: list[float]) -> None: ...
    @property
    def probs(self) -> list[float]: ...
    def sample(self, *, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

# Distribution factory functions

def normal(mean: float, std: float) -> Normal:
    """Create a Normal distribution."""

def beta(alpha: float, beta: float) -> Beta:
    """Create a Beta distribution."""

def uniform(low: float, high: float) -> Uniform:
    """Create a Uniform distribution."""

def gamma(shape: float, rate: float) -> Gamma:
    """Create a Gamma distribution."""

def bernoulli(p: float) -> Bernoulli:
    """Create a Bernoulli distribution."""

def categorical(probs: list[float]) -> Categorical:
    """Create a Categorical distribution."""

# Context types

class Context:
    """Thread-safe execution context for probabilistic programs.

    Optimized for concurrent forward sampling and inference workloads.
    Uses Arc<RwLock<...>> internally for thread safety.
    """

    def __init__(self) -> None: ...
    def sample(self, name: str, distribution: Any) -> float:
        """Sample from a distribution at the given address."""

    def observe(self, name: str, distribution: Any, value: float) -> None:
        """Observe a value from a distribution at the given address."""

    def enter_scope(self, name: str) -> None:
        """Enter a hierarchical scope for address organization."""

    def exit_scope(self) -> None:
        """Exit the current hierarchical scope."""

    def get_trace(self) -> ExecutionTrace:
        """Get the current execution trace."""

    def reset(self) -> None:
        """Reset the execution trace."""

    def __repr__(self) -> str: ...

class ScopeManager:
    """Context manager for automatic scope management."""

    def __enter__(self) -> None: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool: ...

def scope(ctx: Context, name: str) -> ScopeManager:
    """Create a scope context manager."""

# Trace types

class TraceSite:
    """A single site in the execution trace."""

    @property
    def name(self) -> str: ...
    @property
    def address(self) -> str: ...
    @property
    def is_sample(self) -> bool: ...
    @property
    def is_observed(self) -> bool: ...
    @property
    def value(self) -> float: ...
    @property
    def log_prob(self) -> float: ...
    @property
    def dist_type(self) -> str: ...
    def __repr__(self) -> str: ...

class ExecutionTrace:
    """Complete execution trace of a probabilistic program."""

    @property
    def total_log_prob(self) -> float: ...
    def sites(self) -> list[TraceSite]:
        """Get all sample sites."""

    def sites_dict(self) -> dict[str, TraceSite]:
        """Get all sample sites as a dictionary."""

    def get_value(self, address: str) -> float | None:
        """Get value at a specific address."""

    def get_log_prob(self, address: str) -> float | None:
        """Get log probability at a specific address."""

    def values(self) -> dict[str, float]:
        """Get all values."""

    def sample_values(self) -> dict[str, float]:
        """Get values for sample sites only."""

    def observed_values(self) -> dict[str, float]:
        """Get values for observed sites only."""

    @property
    def num_samples(self) -> int: ...
    @property
    def num_observations(self) -> int: ...
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

# MCMC types

class MCMCConfig:
    """Configuration for MCMC sampling."""

    def __init__(
        self,
        *,
        chains: int | None = None,
        warmup: int | None = None,
        samples: int | None = None,
        thin: int | None = None,
        seed: int | None = None,
        init_method: InitMethod | None = None,
    ) -> None: ...
    @property
    def chains(self) -> int: ...
    @property
    def warmup(self) -> int: ...
    @property
    def samples(self) -> int: ...
    @property
    def thin(self) -> int: ...
    @property
    def seed(self) -> int | None: ...
    def __repr__(self) -> str: ...

class MCMCResult:
    """Results from MCMC sampling."""

    @property
    def samples(self) -> Any:  # numpy.ndarray
        """Get all samples as numpy array."""

    @property
    def diagnostics(self) -> ChainDiagnostics:
        """Get chain diagnostics."""

    @property
    def chains(self) -> list[list[float]]:
        """Get all chains."""

    @property
    def num_chains(self) -> int: ...
    def chain_samples(self, chain_id: int) -> Any:  # numpy.ndarray
        """Get samples for a specific chain."""

    def mean(self) -> float:
        """Overall mean across all chains."""

    def std(self) -> float:
        """Overall standard deviation."""

    def r_hat(self) -> float:
        """R-hat convergence diagnostic."""

    def effective_sample_size(self) -> float:
        """Effective sample size."""

    def quantiles(self, probs: list[float]) -> list[float]:
        """Compute quantiles."""

    def hdi(self, prob: float) -> tuple[float, float]:
        """Compute highest density interval."""

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

class ChainDiagnostics:
    """Diagnostics for MCMC chains."""

    @property
    def r_hat(self) -> float:
        """R-hat convergence diagnostic."""

    @property
    def ess(self) -> float:
        """Effective sample size."""

    @property
    def ess_per_second(self) -> float:
        """Effective sample size per second."""

    @property
    def acceptance_rate(self) -> float:
        """Overall acceptance rate."""

    @property
    def divergences(self) -> int:
        """Number of divergences."""

    def is_converged(self) -> bool:
        """Check if chains have converged."""

    def warnings(self) -> list[str]:
        """Get diagnostic warnings."""

    def __repr__(self) -> str: ...

class MetropolisHastings:
    """Metropolis-Hastings MCMC sampler.

    Single-threaded MCMC implementation optimized for high-performance sampling.
    Uses MCMCContext internally for optimal trace operations.
    """

    def __init__(self, step_size: float) -> None: ...
    @property
    def step_size(self) -> float: ...
    @step_size.setter
    def step_size(self, value: float) -> None: ...
    def sample(self, program: Callable[[Any], float], config: MCMCConfig) -> MCMCResult:
        """Run MCMC sampling with the given program and configuration."""

    def __repr__(self) -> str: ...

# Initialization methods

class InitMethod:
    """Base class for initialization methods."""

class FromPrior(InitMethod):
    """Initialize from prior distributions."""

    def __init__(self) -> None: ...

class FromValue(InitMethod):
    """Initialize from specific values."""

    def __init__(self, values: dict[str, float]) -> None: ...

class Jittered(InitMethod):
    """Initialize with jittered values."""

    def __init__(self, base: InitMethod, scale: float = 0.1) -> None: ...

def from_prior() -> FromPrior:
    """Create prior initialization."""

def from_value(values: list[float]) -> FromValue:
    """Create value initialization."""

def jittered(scale: float = 0.1) -> Jittered:
    """Create jittered initialization."""

# Export list
__all__ = [
    # Core context and tracing
    "Context",
    "ExecutionTrace",
    "TraceSite",
    "scope",
    "ScopeManager",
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
]
