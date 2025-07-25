"""Type stubs for Aleator Python bindings."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .burn_backend import AutodiffScalar, Gradients, backward

__version__: str

# Backend Types

class NativeBackend:
    """Native CPU backend for computations."""

    def __init__(self) -> None: ...

class BurnBackend:
    """Burn backend with automatic differentiation support."""

    def __init__(self) -> None: ...
    @property
    def supports_autodiff(self) -> bool: ...
    @property
    def backend_type(self) -> str: ...

# Core Classes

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

class ExecutionTrace:
    """Execution trace containing all sample sites."""

    def total_log_prob(self) -> float:
        """Get total log probability of the trace."""

    def sites(self) -> list[TraceSite]:
        """Get all trace sites."""

    def get_site(self, address: str) -> TraceSite | None:
        """Get a specific site by address."""

    def __len__(self) -> int: ...

# Distribution Base Types

class Normal:
    """Normal (Gaussian) distribution."""

    def __init__(self, mean: float, std: float, *, backend: NativeBackend | BurnBackend | None = None) -> None: ...
    @property
    def mean(self) -> float: ...
    @property
    def std(self) -> float: ...
    def sample(self, seed: int | None = None) -> float:
        """Sample a single value from the distribution."""

    def sample_n(self, size: int, seed: int | None = None) -> NDArray[np.float64]:
        """Sample multiple values from the distribution."""

    def log_prob(self, value: float) -> float:
        """Compute log probability of a value."""

    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute log probabilities for multiple values."""

class Beta:
    """Beta distribution."""

    def __init__(self, alpha: float, beta: float, *, backend: NativeBackend | BurnBackend | None = None) -> None: ...
    @property
    def alpha(self) -> float: ...
    @property
    def beta(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def sample_n(self, size: int, seed: int | None = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Uniform:
    """Uniform distribution."""

    def __init__(self, low: float, high: float, *, backend: NativeBackend | BurnBackend | None = None) -> None: ...
    @property
    def low(self) -> float: ...
    @property
    def high(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def sample_n(self, size: int, seed: int | None = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Gamma:
    """Gamma distribution."""

    def __init__(self, shape: float, rate: float, *, backend: NativeBackend | BurnBackend | None = None) -> None: ...
    @property
    def shape(self) -> float: ...
    @property
    def rate(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def sample_n(self, size: int, seed: int | None = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Bernoulli:
    """Bernoulli distribution."""

    def __init__(self, p: float, *, backend: NativeBackend | BurnBackend | None = None) -> None: ...
    @property
    def p(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def sample_n(self, size: int, seed: int | None = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Categorical:
    """Categorical distribution."""

    def __init__(self, probs: list[float], *, backend: NativeBackend | BurnBackend | None = None) -> None: ...
    @property
    def probs(self) -> list[float]: ...
    def sample(self, seed: int | None = None) -> float: ...
    def sample_n(self, size: int, seed: int | None = None) -> NDArray[np.float64]: ...
    def log_prob(self, value: float) -> float: ...
    def log_prob_batch(self, values: NDArray[np.float64]) -> NDArray[np.float64]: ...

# Distribution Factory Functions

def normal(backend: NativeBackend | BurnBackend, mean: float, std: float) -> Normal:
    """Create a Normal distribution."""

def beta(backend: NativeBackend | BurnBackend, alpha: float, beta: float) -> Beta:
    """Create a Beta distribution."""

def uniform(backend: NativeBackend | BurnBackend, low: float, high: float) -> Uniform:
    """Create a Uniform distribution."""

def gamma(backend: NativeBackend | BurnBackend, shape: float, rate: float) -> Gamma:
    """Create a Gamma distribution."""

def bernoulli(backend: NativeBackend | BurnBackend, p: float) -> Bernoulli:
    """Create a Bernoulli distribution."""

def categorical(backend: NativeBackend | BurnBackend, probs: list[float]) -> Categorical:
    """Create a Categorical distribution."""

# MCMC Classes

class InitMethod:
    """Base class for MCMC initialization methods."""

def from_prior() -> InitMethod:
    """Initialize from the prior distribution."""

def from_value(values: list[float]) -> InitMethod:
    """Initialize from specific values."""

def jittered(scale: float) -> InitMethod:
    """Initialize with random jitter."""

class MCMCConfig:
    """Configuration for MCMC sampling."""

    def __init__(
        self,
        chains: int = 4,
        warmup: int = 1000,
        samples: int = 1000,
        thin: int = 1,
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

class ChainDiagnostics:
    """Diagnostics for MCMC chains."""

    @property
    def r_hat(self) -> float: ...
    @property
    def ess(self) -> float: ...
    @property
    def ess_per_second(self) -> float: ...
    @property
    def acceptance_rate(self) -> float: ...
    @property
    def divergences(self) -> int: ...
    def is_converged(self) -> bool: ...
    def warnings(self) -> list[str]: ...

class MCMCResult:
    """Results from MCMC sampling."""

    @property
    def samples(self) -> NDArray[np.float64]: ...
    @property
    def chains(self) -> list[NDArray[np.float64]]: ...
    @property
    def diagnostics(self) -> ChainDiagnostics: ...
    def mean(self) -> float: ...
    def std(self) -> float: ...
    def quantiles(self, q: list[float]) -> NDArray[np.float64]: ...
    def hdi(self, prob: float = 0.95) -> tuple[float, float]: ...
    def __len__(self) -> int: ...

class MetropolisHastings:
    """Metropolis-Hastings MCMC sampler."""

    def __init__(self, step_size: float) -> None: ...
    @property
    def step_size(self) -> float: ...
    @step_size.setter
    def step_size(self, value: float) -> None: ...
    def sample(self, program: Callable[[Context], float], config: MCMCConfig) -> MCMCResult: ...

class HMCConfig:
    """Configuration for Hamiltonian Monte Carlo sampler."""

    def __init__(
        self,
        step_size: float = 0.1,
        num_leapfrog_steps: int = 10,
        adapt_mass_matrix: bool = True,
        adapt_step_size: bool = True,
        target_accept_rate: float = 0.65,
        max_energy_divergence: float = 1000.0,
    ) -> None: ...
    @property
    def step_size(self) -> float: ...
    @step_size.setter
    def step_size(self, value: float) -> None: ...
    @property
    def num_leapfrog_steps(self) -> int: ...
    @num_leapfrog_steps.setter
    def num_leapfrog_steps(self, value: int) -> None: ...
    @property
    def adapt_mass_matrix(self) -> bool: ...
    @adapt_mass_matrix.setter
    def adapt_mass_matrix(self, value: bool) -> None: ...
    @property
    def adapt_step_size(self) -> bool: ...
    @adapt_step_size.setter
    def adapt_step_size(self, value: bool) -> None: ...
    @property
    def target_accept_rate(self) -> float: ...
    @target_accept_rate.setter
    def target_accept_rate(self, value: float) -> None: ...
    @property
    def max_energy_divergence(self) -> float: ...
    @max_energy_divergence.setter
    def max_energy_divergence(self, value: float) -> None: ...

class HMC:
    """Hamiltonian Monte Carlo sampler."""

    def __init__(self, model: Callable[[MCMCContext], None], config: HMCConfig | None = None) -> None: ...
    @property
    def config(self) -> HMCConfig: ...
    def sample(
        self, num_samples: int, num_warmup: int = 0, chains: int = 1, seed: int | None = None
    ) -> dict[str, list[float]] | list[dict[str, list[float]]]: ...

# Context Classes

class Context:
    """Execution context for probabilistic programs."""

    def __init__(self, backend: NativeBackend | BurnBackend, seed: int | None = None) -> None: ...
    @property
    def backend(self) -> NativeBackend | BurnBackend: ...
    def sample(self, name: str, distribution: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical) -> float: ...
    def observe(
        self,
        name: str,
        distribution: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical,
        value: float,
    ) -> None: ...
    def sample_batch(
        self,
        names: list[str],
        distribution: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical,
    ) -> NDArray[np.float64]: ...
    def observe_batch(
        self,
        names: list[str],
        distribution: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical,
        values: NDArray[np.float64],
    ) -> None: ...
    def enter_scope(self, name: str) -> None: ...
    def exit_scope(self) -> None: ...
    def trace(self) -> ExecutionTrace: ...
    def clear_trace(self) -> None: ...

class MCMCContext:
    """MCMC execution context for probabilistic programs."""

    def backend(self) -> NativeBackend | BurnBackend: ...
    def sample(self, name: str, distribution: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical) -> float: ...
    def observe(
        self,
        name: str,
        distribution: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical,
        value: float,
    ) -> None: ...
    def enter_scope(self, name: str) -> None: ...
    def exit_scope(self) -> None: ...

def scope(ctx: Context, name: str) -> _ScopeManager:
    """Create a scope context manager."""

class _ScopeManager:
    """Context manager for hierarchical scopes."""

    def __enter__(self) -> _ScopeManager: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> bool: ...

# Utility Functions

def forward_sample(
    distribution: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical,
    n: int,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Forward sample from a distribution."""

# Re-exports from burn_backend
__all__ = [
    # Backend
    "NativeBackend",
    "BurnBackend",
    # Core
    "TraceSite",
    "ExecutionTrace",
    "Context",
    "scope",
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
    "from_prior",
    "from_value",
    "jittered",
    "MCMCConfig",
    "ChainDiagnostics",
    "MCMCResult",
    "MetropolisHastings",
    "HMCConfig",
    "HMC",
    # Utility
    "forward_sample",
    # Burn backend
    "AutodiffScalar",
    "Gradients",
    "backward",
]
