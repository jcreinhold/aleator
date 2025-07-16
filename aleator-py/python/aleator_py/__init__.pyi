"""Type stubs for Aleator Python bindings."""

from typing import Callable, List, Optional, Tuple, Union, overload
import numpy as np
from numpy.typing import NDArray

__version__: str

# Core Classes

class Context:
    """Execution context for probabilistic programs."""
    
    def __init__(self, seed: Optional[int] = None) -> None: ...
    
    def sample(self, name: str, distribution: Distribution) -> float:
        """Sample from a distribution and record it in the trace."""
        ...
    
    def observe(self, name: str, distribution: Distribution, value: float) -> None:
        """Observe a value from a distribution."""
        ...
    
    def sample_batch(self, names: List[str], distribution: Distribution) -> NDArray[np.float64]:
        """Sample multiple values from a distribution (batch operation)."""
        ...
    
    def observe_batch(
        self, names: List[str], distribution: Distribution, values: NDArray[np.float64]
    ) -> None:
        """Observe multiple values from a distribution (batch operation)."""
        ...
    
    def trace(self) -> ExecutionTrace:
        """Get the execution trace."""
        ...

class ExecutionTrace:
    """Execution trace containing all sample sites."""
    
    def total_log_prob(self) -> float:
        """Get total log probability of the trace."""
        ...
    
    def sites(self) -> List[TraceSite]:
        """Get all trace sites."""
        ...
    
    def get_site(self, address: str) -> Optional[TraceSite]:
        """Get a specific site by address."""
        ...
    
    def __len__(self) -> int: ...

class TraceSite:
    """Individual sample or observe site in a trace."""
    
    @property
    def address(self) -> str: ...
    
    @property
    def value(self) -> float: ...
    
    @property
    def log_prob(self) -> float: ...
    
    @property
    def is_observed(self) -> bool: ...

# Distribution Base Types

Distribution = Union[
    Normal, Beta, Uniform, Gamma, Bernoulli, Categorical
]

class Normal:
    """Normal (Gaussian) distribution."""
    
    def __init__(self, mean: float, std: float) -> None: ...
    
    @property
    def mean(self) -> float: ...
    
    @property
    def std(self) -> float: ...
    
    def sample(self) -> float:
        """Sample a single value from the distribution."""
        ...
    
    def sample_n(self, size: int, seed: Optional[int] = None) -> NDArray[np.float64]:
        """Sample multiple values from the distribution."""
        ...
    
    def log_prob(self, value: float) -> float:
        """Compute log probability of a value."""
        ...
    
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute log probabilities for multiple values."""
        ...

class Beta:
    """Beta distribution."""
    
    def __init__(self, alpha: float, beta: float) -> None: ...
    
    @property
    def alpha(self) -> float: ...
    
    @property
    def beta(self) -> float: ...
    
    def sample(self) -> float: ...
    def sample_n(self, size: int, seed: Optional[int] = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Uniform:
    """Uniform distribution."""
    
    def __init__(self, low: float, high: float) -> None: ...
    
    @property
    def low(self) -> float: ...
    
    @property
    def high(self) -> float: ...
    
    def sample(self) -> float: ...
    def sample_n(self, size: int, seed: Optional[int] = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Gamma:
    """Gamma distribution."""
    
    def __init__(self, shape: float, rate: float) -> None: ...
    
    @property
    def shape(self) -> float: ...
    
    @property
    def rate(self) -> float: ...
    
    def sample(self) -> float: ...
    def sample_n(self, size: int, seed: Optional[int] = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Bernoulli:
    """Bernoulli distribution."""
    
    def __init__(self, p: float) -> None: ...
    
    @property
    def p(self) -> float: ...
    
    def sample(self) -> float: ...
    def sample_n(self, size: int, seed: Optional[int] = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Categorical:
    """Categorical distribution."""
    
    def __init__(self, probs: List[float]) -> None: ...
    
    @property
    def probs(self) -> List[float]: ...
    
    def sample(self) -> float: ...
    def sample_n(self, size: int, seed: Optional[int] = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

# Distribution Factory Functions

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

# MCMC Classes

class MCMCConfig:
    """Configuration for MCMC sampling."""
    
    def __init__(
        self,
        chains: int = 4,
        warmup: int = 1000,
        samples: int = 1000,
        thin: int = 1,
        seed: Optional[int] = None,
        init_method: Optional[InitMethod] = None,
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
    def seed(self) -> Optional[int]: ...

class InitMethod:
    """Base class for MCMC initialization methods."""
    ...

def from_prior() -> InitMethod:
    """Initialize from the prior distribution."""
    ...

def from_value(values: List[float]) -> InitMethod:
    """Initialize from specific values."""
    ...

def jittered(scale: float) -> InitMethod:
    """Initialize with jittered values around zero."""
    ...

class MetropolisHastings:
    """Metropolis-Hastings MCMC sampler."""
    
    def __init__(self, step_size: float) -> None: ...
    
    @property
    def step_size(self) -> float: ...
    
    @step_size.setter
    def step_size(self, value: float) -> None: ...
    
    def sample(
        self,
        program: Callable[[Context], float],
        config: MCMCConfig,
    ) -> MCMCResult:
        """Run MCMC sampling on a probabilistic program."""
        ...

class MCMCResult:
    """Result of MCMC sampling containing samples and diagnostics."""
    
    @property
    def samples(self) -> NDArray[np.float64]:
        """Combined samples from all chains."""
        ...
    
    @property
    def chains(self) -> List[NDArray[np.float64]]:
        """Individual chain samples."""
        ...
    
    @property
    def diagnostics(self) -> ChainDiagnostics:
        """Convergence diagnostics."""
        ...
    
    def mean(self) -> float:
        """Compute mean of samples."""
        ...
    
    def std(self) -> float:
        """Compute standard deviation of samples."""
        ...
    
    def quantiles(self, q: List[float]) -> NDArray[np.float64]:
        """Compute quantiles of samples."""
        ...
    
    def hdi(self, prob: float = 0.94) -> Tuple[float, float]:
        """Compute highest density interval."""
        ...
    
    def __len__(self) -> int: ...

class ChainDiagnostics:
    """Convergence diagnostics for MCMC chains."""
    
    @property
    def r_hat(self) -> float:
        """Gelman-Rubin convergence statistic."""
        ...
    
    @property
    def ess(self) -> float:
        """Effective sample size."""
        ...
    
    @property
    def ess_per_second(self) -> float:
        """Effective samples per second."""
        ...
    
    @property
    def acceptance_rate(self) -> float:
        """Acceptance rate for proposals."""
        ...
    
    @property
    def divergences(self) -> int:
        """Number of divergent transitions."""
        ...
    
    def is_converged(self) -> bool:
        """Check if chains have converged."""
        ...
    
    def warnings(self) -> List[str]:
        """Get diagnostic warnings."""
        ...

# Utility Functions

def forward_sample(
    dist: Distribution, size: int, seed: Optional[int] = None
) -> NDArray[np.float64]:
    """Simple forward sampling for benchmarking."""
    ...