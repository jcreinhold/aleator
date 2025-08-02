"""Type stubs for aleator Python bindings.

This module provides high-performance probabilistic programming with
Sequential Monte Carlo (SMC) and Markov Chain Monte Carlo (MCMC) algorithms.
"""

from collections.abc import Callable
from typing import Any, Protocol, overload

import numpy as np
from numpy.typing import NDArray

# Version information
__version__: str

# Context types

class Context:
    """Context for probabilistic programming.

    The Context tracks the execution trace and allows sampling from
    and observing distributions.

    Note:
        Uses an MCMC-optimized trace that stores only parameters (sampled values),
        not observations. Observations contribute to the total log probability but
        don't appear as sites in the trace. This design provides significant
        performance benefits for MCMC workloads.

    """

    def __init__(self) -> None: ...
    def sample(self, address: str, distribution: Distribution) -> float:
        """Sample from a distribution.

        Args:
            address: Variable name/address
            distribution: Distribution to sample from

        Returns:
            Sampled value

        """

    def observe(self, address: str, distribution: Distribution, value: float) -> None:
        """Observe a value from a distribution.

        Args:
            address: Variable name/address
            distribution: Distribution to observe from
            value: Observed value

        """

    def get_trace(self) -> ExecutionTrace:
        """Get the execution trace."""

    def clear_trace(self) -> None:
        """Clear the execution trace."""

    def enter_scope(self, name: str) -> None:
        """Enter a hierarchical scope."""

    def exit_scope(self) -> None:
        """Exit the current scope."""

class MCMCContext:
    """MCMC-specific context (used within MCMC sampling)."""

    # This is typically not constructed directly by users
    def sample(self, address: str, distribution: Distribution) -> float: ...
    def observe(self, address: str, distribution: Distribution, value: float) -> None: ...

class SMCContext:
    """SMC-specific context (used within SMC sampling).

    Tracks observation likelihoods separately from prior probabilities
    for proper weight calculation.
    """

    # This is typically not constructed directly by users
    def sample(self, address: str, distribution: Distribution) -> float: ...
    def observe(self, address: str, distribution: Distribution, value: float) -> None: ...
    @property
    def log_prior(self) -> float:
        """Log prior probability (excluding observations)."""

    @property
    def log_likelihood(self) -> float:
        """Log likelihood (observations only)."""

    @property
    def log_prob(self) -> float:
        """Total log probability (prior + likelihood)."""

# Distribution types

class Distribution(Protocol):
    """Base protocol for distributions."""

    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...

class Normal:
    """Normal (Gaussian) distribution.

    Args:
        mean: Mean of the distribution
        std: Standard deviation (must be positive)

    """

    def __init__(self, mean: float, std: float) -> None: ...
    @property
    def mean(self) -> float: ...
    @property
    def std(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def cdf(self, value: float) -> float: ...

class Beta:
    """Beta distribution.

    Args:
        alpha: First shape parameter (must be positive)
        beta: Second shape parameter (must be positive)

    """

    def __init__(self, alpha: float, beta: float) -> None: ...
    @property
    def alpha(self) -> float: ...
    @property
    def beta(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def cdf(self, value: float) -> float: ...

class Uniform:
    """Uniform distribution.

    Args:
        low: Lower bound
        high: Upper bound (must be > low)

    """

    def __init__(self, low: float, high: float) -> None: ...
    @property
    def low(self) -> float: ...
    @property
    def high(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def cdf(self, value: float) -> float: ...

class Gamma:
    """Gamma distribution.

    Args:
        shape: Shape parameter (must be positive)
        rate: Rate parameter (must be positive)

    """

    def __init__(self, shape: float, rate: float) -> None: ...
    @property
    def shape(self) -> float: ...
    @property
    def rate(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...
    def cdf(self, value: float) -> float: ...

class Bernoulli:
    """Bernoulli distribution.

    Args:
        p: Probability of success (must be in [0, 1])

    """

    def __init__(self, p: float) -> None: ...
    @property
    def p(self) -> float: ...
    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...

class Categorical:
    """Categorical distribution.

    Args:
        probs: Probabilities for each category (must sum to 1)

    """

    def __init__(self, probs: list[float] | NDArray[np.float64]) -> None: ...
    @property
    def probs(self) -> list[float]: ...
    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...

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

def categorical(probs: list[float] | NDArray[np.float64]) -> Categorical:
    """Create a Categorical distribution."""

# MCMC types

class MetropolisHastings:
    """Metropolis-Hastings MCMC sampler.

    Args:
        step_size: Proposal distribution step size (must be positive)

    """

    def __init__(self, step_size: float) -> None: ...
    @property
    def step_size(self) -> float: ...
    @step_size.setter
    def step_size(self, value: float) -> None: ...
    def sample(self, program: Callable[[MCMCContext], float], config: MCMCConfig) -> MCMCResult:
        """Run MCMC sampling.

        Args:
            program: Model function that takes a context and returns a value
            config: MCMC configuration

        Returns:
            MCMC sampling results

        """

class MCMCConfig:
    """MCMC configuration.

    Args:
        chains: Number of chains (default: 4)
        warmup: Number of warmup samples (default: 1000)
        samples: Number of samples per chain (default: 1000)
        thin: Thinning interval (default: 1)
        seed: Random seed (optional)
        init_method: Initialization method (optional)

    """

    def __init__(
        self,
        chains: int | None = None,
        warmup: int | None = None,
        samples: int | None = None,
        thin: int | None = None,
        seed: int | None = None,
        init_method: InitMethod | None = None,
    ) -> None: ...
    def set_chains(self, chains: int) -> MCMCConfig: ...
    def set_warmup(self, warmup: int) -> MCMCConfig: ...
    def set_samples(self, samples: int) -> MCMCConfig: ...
    def set_thin(self, thin: int) -> MCMCConfig: ...
    def set_seed(self, seed: int) -> MCMCConfig: ...
    def init_method(self, method: InitMethod) -> MCMCConfig: ...
    @staticmethod
    def create_default() -> MCMCConfig: ...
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

class MCMCResult:
    """Result of MCMC sampling."""

    @property
    def samples(self) -> NDArray[np.float64]:
        """Combined samples from all chains."""

    @property
    def chains(self) -> list[NDArray[np.float64]]:
        """Samples organized by chain."""

    @property
    def diagnostics(self) -> ChainDiagnostics:
        """Chain diagnostics."""

    @property
    def parameter_samples(self) -> dict[str, NDArray[np.float64]]:
        """Samples for each parameter."""

class ChainDiagnostics:
    """MCMC chain diagnostics."""

    @property
    def r_hat(self) -> float:
        """Gelman-Rubin R-hat statistic."""

    @property
    def ess(self) -> float:
        """Effective sample size."""

    @property
    def acceptance_rate(self) -> float:
        """Acceptance rate."""

# SMC types

class SMC:
    """Sequential Monte Carlo sampler."""

    def __init__(self) -> None: ...
    def run(
        self, program: Callable[[SMCContext, float, int], float], observations: list[float], config: SMCConfig
    ) -> SMCResult:
        """Run SMC inference.

        Args:
            program: Model function that takes (context, observation, index)
            observations: List of observations to process
            config: SMC configuration

        Returns:
            SMC results

        """

    def run_multiple(
        self,
        program: Callable[[SMCContext, float, int], float],
        observations: list[float],
        config: SMCConfig,
        num_runs: int,
    ) -> list[SMCResult]:
        """Run SMC multiple times with different seeds."""

class SMCConfig:
    """SMC configuration.

    Args:
        num_particles: Number of particles (default: 1000)
        resampling_method: Resampling strategy (default: Systematic)
        ess_threshold: ESS threshold for resampling (default: 0.5)
        seed: Random seed (optional)

    """

    def __init__(
        self,
        num_particles: int | None = None,
        resampling_method: ResamplingMethod | None = None,
        ess_threshold: float | None = None,
        seed: int | None = None,
    ) -> None: ...
    def set_num_particles(self, num_particles: int) -> SMCConfig: ...
    def set_resampling_method(self, method: ResamplingMethod) -> SMCConfig: ...
    def set_ess_threshold(self, threshold: float) -> SMCConfig: ...
    def set_seed(self, seed: int) -> SMCConfig: ...
    @staticmethod
    def create_default() -> SMCConfig: ...
    @property
    def num_particles(self) -> int: ...
    @property
    def ess_threshold(self) -> float: ...
    @property
    def seed(self) -> int | None: ...

class ResamplingMethod:
    """Resampling method enumeration."""

    Systematic: ResamplingMethod
    Multinomial: ResamplingMethod
    Stratified: ResamplingMethod
    Residual: ResamplingMethod

class SMCResult:
    """Result of SMC inference."""

    @property
    def particles(self) -> NDArray[np.float64]:
        """Particle values."""

    @property
    def weights(self) -> NDArray[np.float64]:
        """Normalized particle weights."""

    @property
    def log_weights(self) -> NDArray[np.float64]:
        """Log weights before normalization."""

    @property
    def ess(self) -> float:
        """Effective sample size."""

    @property
    def ess_ratio(self) -> float:
        """ESS as ratio of total particles."""

    @property
    def resampling_count(self) -> int:
        """Number of times resampling occurred."""

    @property
    def log_marginal_likelihood(self) -> float:
        """Estimated log marginal likelihood."""

    @property
    def num_particles(self) -> int:
        """Number of particles."""

    @property
    def mean(self) -> float:
        """Weighted mean of particles."""

    @property
    def variance(self) -> float:
        """Weighted variance of particles."""

    @property
    def std(self) -> float:
        """Weighted standard deviation."""

    def credible_interval(self, confidence: float) -> tuple[float, float]:
        """Compute credible interval."""

    def weighted_quantile(self, q: float) -> float:
        """Compute weighted quantile."""

    def top_particles(self, n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Get top n particles by weight."""

    def __len__(self) -> int: ...

# Trace types

class TraceSite:
    """Single site in execution trace."""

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
    def distribution_name(self) -> str: ...

class ExecutionTrace:
    """Execution trace of a probabilistic program."""

    @property
    def total_log_prob(self) -> float: ...
    @property
    def sites(self) -> list[TraceSite]: ...
    def get_site(self, address: str) -> TraceSite | None: ...
    def __len__(self) -> int: ...

# Initialization methods

class InitMethod(Protocol):
    """Base protocol for initialization methods."""

    ...

class FromPrior:
    """Initialize from prior distribution."""

class FromValue:
    """Initialize from specific values."""

    def __init__(self, values: list[float]) -> None: ...
    @property
    def values(self) -> list[float]: ...

class Jittered:
    """Initialize with jittered values."""

    def __init__(self, scale: float) -> None: ...
    @property
    def scale(self) -> float: ...

def from_prior() -> FromPrior:
    """Create from-prior initialization."""

def from_value(values: list[float]) -> FromValue:
    """Create from-value initialization."""

def jittered(scale: float) -> Jittered:
    """Create jittered initialization."""

# Context manager

class scope:  # noqa: N801
    """Context manager for hierarchical scoping."""

    def __init__(self, ctx: Context, name: str) -> None: ...
    def __enter__(self) -> None: ...
    def __exit__(self, *args: Any) -> None: ...
