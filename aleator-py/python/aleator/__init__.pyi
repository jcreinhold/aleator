"""Type stubs for Aleator Python bindings - scalar-first probabilistic programming"""

from typing import Any, Optional, List, Dict
from collections.abc import Callable

# Backend types

class NativeBackend:
    """Native backend for CPU-based computation with optimal scalar performance."""
    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

# Distribution types

class Normal:
    """Normal (Gaussian) distribution."""
    
    def __init__(self, mean: float, std: float) -> None: ...
    
    @property
    def mean(self) -> float: ...
    
    @property
    def std(self) -> float: ...
    
    def sample(self, *, seed: Optional[int] = None) -> float:
        """Sample a value from the distribution."""
        ...
    
    def log_prob(self, value: float) -> float:
        """Compute log probability of a value."""
        ...
    
    def __repr__(self) -> str: ...

class Beta:
    """Beta distribution on [0, 1]."""
    
    def __init__(self, alpha: float, beta: float) -> None: ...
    
    @property
    def alpha(self) -> float: ...
    
    @property  
    def beta(self) -> float: ...
    
    def sample(self, *, seed: Optional[int] = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Uniform:
    """Uniform distribution on [low, high)."""
    
    def __init__(self, low: float, high: float) -> None: ...
    
    @property
    def low(self) -> float: ...
    
    @property
    def high(self) -> float: ...
    
    def sample(self, *, seed: Optional[int] = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Gamma:
    """Gamma distribution for positive values."""
    
    def __init__(self, shape: float, rate: float) -> None: ...
    
    @property
    def shape(self) -> float: ...
    
    @property
    def rate(self) -> float: ...
    
    def sample(self, *, seed: Optional[int] = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Bernoulli:
    """Bernoulli distribution for binary outcomes."""
    
    def __init__(self, p: float) -> None: ...
    
    @property
    def p(self) -> float: ...
    
    def sample(self, *, seed: Optional[int] = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

class Categorical:
    """Categorical distribution over K categories."""
    
    def __init__(self, probs: List[float]) -> None: ...
    
    @property
    def probs(self) -> List[float]: ...
    
    def sample(self, *, seed: Optional[int] = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def __repr__(self) -> str: ...

# Distribution factory functions

def normal(mean: float, std: float) -> Normal:
    """Create a Normal distribution."""
    ...

def beta(alpha: float, beta: float) -> Beta:
    """Create a Beta distribution."""
    ...

def uniform(low: float, high: float) -> Uniform:
    """Create a Uniform distribution."""
    ...

def gamma(shape: float, rate: float) -> Gamma:
    """Create a Gamma distribution."""
    ...

def bernoulli(p: float) -> Bernoulli:
    """Create a Bernoulli distribution."""
    ...

def categorical(probs: List[float]) -> Categorical:
    """Create a Categorical distribution."""
    ...

# Context types

class Context:
    """Execution context for probabilistic programs."""
    
    def __init__(self) -> None: ...
    
    def sample(self, name: str, distribution: Any) -> float:
        """Sample from a distribution."""
        ...
    
    def observe(self, name: str, distribution: Any, value: float) -> None:
        """Observe a value from a distribution."""
        ...
    
    def enter_scope(self, name: str) -> None:
        """Enter a hierarchical scope."""
        ...
    
    def exit_scope(self) -> None:
        """Exit the current scope."""
        ...
    
    def get_trace(self) -> ExecutionTrace:
        """Get the current execution trace."""
        ...
    
    def reset(self) -> None:
        """Reset the execution trace."""
        ...
    
    @property
    def backend(self) -> NativeBackend: ...
    
    def __repr__(self) -> str: ...

class ScopeManager:
    """Context manager for automatic scope management."""
    def __enter__(self) -> None: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool: ...

def scope(ctx: Context, name: str) -> ScopeManager:
    """Create a scope context manager."""
    ...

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
    
    def sites(self) -> List[TraceSite]:
        """Get all sample sites."""
        ...
    
    def sites_dict(self) -> Dict[str, TraceSite]:
        """Get all sample sites as a dictionary."""
        ...
    
    def get_value(self, address: str) -> Optional[float]:
        """Get value at a specific address."""
        ...
    
    def get_log_prob(self, address: str) -> Optional[float]:
        """Get log probability at a specific address."""
        ...
    
    def values(self) -> Dict[str, float]:
        """Get all values."""
        ...
    
    def sample_values(self) -> Dict[str, float]:
        """Get values for sample sites only."""
        ...
    
    def observed_values(self) -> Dict[str, float]:
        """Get values for observed sites only."""
        ...
    
    @property
    def num_samples(self) -> int: ...
    
    @property
    def num_observations(self) -> int: ...
    
    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...

# MCMC types

class MCMCContext:
    """Context for MCMC sampling."""
    
    def sample(self, name: str, distribution: Any) -> float:
        """Sample from a distribution."""
        ...
    
    def observe(self, name: str, distribution: Any, value: float) -> None:
        """Observe a value from a distribution."""
        ...
    
    def enter_scope(self, name: str) -> None:
        """Enter a hierarchical scope."""
        ...
    
    def exit_scope(self) -> None:
        """Exit the current scope."""
        ...
    
    def backend(self) -> NativeBackend:
        """Get the backend."""
        ...
    
    def __repr__(self) -> str: ...

class MCMCConfig:
    """Configuration for MCMC sampling."""
    
    def __init__(
        self,
        *,
        num_samples: int = 10000,
        warmup: int = 1000,
        num_chains: int = 4,
        seed: Optional[int] = None,
        progress_bar: bool = True,
        disable_jit: bool = False
    ) -> None: ...
    
    @property
    def num_samples(self) -> int: ...
    
    @property
    def warmup(self) -> int: ...
    
    @property
    def num_chains(self) -> int: ...
    
    @property
    def seed(self) -> Optional[int]: ...
    
    @property
    def progress_bar(self) -> bool: ...
    
    @property
    def disable_jit(self) -> bool: ...
    
    def __repr__(self) -> str: ...

class MCMCResult:
    """Results from MCMC sampling."""
    
    @property
    def samples(self) -> Dict[str, List[float]]:
        """Get samples as a dictionary."""
        ...
    
    @property
    def diagnostics(self) -> ChainDiagnostics:
        """Get chain diagnostics."""
        ...
    
    @property
    def num_samples(self) -> int: ...
    
    @property
    def num_chains(self) -> int: ...
    
    @property
    def sample_rate(self) -> float:
        """Samples per second."""
        ...
    
    def summary(self, *, quantiles: Optional[List[float]] = None) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for each parameter."""
        ...
    
    def __repr__(self) -> str: ...

class ChainDiagnostics:
    """Diagnostics for MCMC chains."""
    
    @property
    def rhat(self) -> Dict[str, float]:
        """R-hat convergence diagnostic."""
        ...
    
    @property
    def ess(self) -> Dict[str, float]:
        """Effective sample size."""
        ...
    
    @property
    def acceptance_rate(self) -> float:
        """Overall acceptance rate."""
        ...
    
    def __repr__(self) -> str: ...

class MetropolisHastings:
    """Metropolis-Hastings MCMC sampler."""
    
    def __init__(self, program: Callable[[MCMCContext], None], config: Optional[MCMCConfig] = None) -> None: ...
    
    def run(self, data: Any, *, init_method: Optional[InitMethod] = None) -> MCMCResult:
        """Run MCMC sampling."""
        ...
    
    def __repr__(self) -> str: ...

# Initialization methods

class InitMethod:
    """Base class for initialization methods."""
    ...

class FromPrior(InitMethod):
    """Initialize from prior distributions."""
    def __init__(self) -> None: ...

class FromValue(InitMethod):
    """Initialize from specific values."""
    def __init__(self, values: Dict[str, float]) -> None: ...

class Jittered(InitMethod):
    """Initialize with jittered values."""
    def __init__(self, base: InitMethod, scale: float = 0.1) -> None: ...

def from_prior() -> FromPrior:
    """Create prior initialization."""
    ...

def from_value(values: Dict[str, float]) -> FromValue:
    """Create value initialization."""
    ...

def jittered(base: InitMethod, scale: float = 0.1) -> Jittered:
    """Create jittered initialization."""
    ...

# Export list
__all__ = [
    # Backend
    "NativeBackend",
    # Core
    "TraceSite",
    "ExecutionTrace",
    "Context",
    "MCMCContext",
    "scope",
    "ScopeManager",
    # Distributions
    "Normal",
    "Beta",
    "Uniform",
    "Gamma",
    "Bernoulli",
    "Categorical",
    "normal",
    "beta",
    "uniform",
    "gamma",
    "bernoulli",
    "categorical",
    # MCMC
    "InitMethod",
    "FromPrior",
    "FromValue",
    "Jittered",
    "from_prior",
    "from_value",
    "jittered",
    "MCMCConfig",
    "ChainDiagnostics",
    "MCMCResult",
    "MetropolisHastings",
]