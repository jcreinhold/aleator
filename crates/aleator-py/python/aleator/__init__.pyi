# pyright: reportUnusedImport=false
"""Type stubs for aleator Python bindings.

This module provides high-performance probabilistic programming with
Sequential Monte Carlo (SMC) and Markov Chain Monte Carlo (MCMC) algorithms.
"""

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from .recording_context import RecordingContext, ValidationError, validate_model
from .symbolic import Symbolic, SymbolicOp, ensure_symbolic, resolve_value, to_rust_value_spec

# Version information
__version__: str

# Distribution protocol

class Distribution(Protocol):
    """Base protocol for distributions."""

    def sample(self, seed: int | None = None) -> float: ...
    def log_prob(self, value: float) -> float: ...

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

# Initialization methods

class InitMethod(Protocol):
    """Base protocol for initialization methods."""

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

# MCMC types

class MCMCConfig:
    """Configuration for MCMC sampling.

    Uses builder pattern for fluent configuration:
    ```python
    config = (MCMCConfig()
        .set_chains(4)
        .set_warmup(1000)
        .set_samples(2000)
        .set_seed(42))
    ```

    Args:
        chains: Number of parallel chains (default: 4)
        warmup: Warmup iterations per chain (default: 1000)
        samples: Sampling iterations per chain (default: 1000)
        thin: Thinning interval (default: 1)
        seed: Random seed for reproducibility
        init_method: How to initialize parameters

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
    def set_chains(self, chains: int) -> "MCMCConfig": ...
    def set_warmup(self, warmup: int) -> "MCMCConfig": ...
    def set_samples(self, samples: int) -> "MCMCConfig": ...
    def set_thin(self, thin: int) -> "MCMCConfig": ...
    def set_seed(self, seed: int) -> "MCMCConfig": ...
    def init_method(self, method: InitMethod) -> "MCMCConfig": ...
    @staticmethod
    def create_default() -> "MCMCConfig": ...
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
    """MCMC convergence diagnostics.

    Implements standard diagnostics from Vehtari et al. (2021).
    """

    @property
    def r_hat(self) -> float:
        """Potential scale reduction factor.

        Values > 1.01 indicate convergence issues.
        """

    @property
    def ess(self) -> float:
        """Effective sample size.

        Estimates number of independent samples.
        """

    @property
    def ess_per_second(self) -> float:
        """ESS per second of sampling."""

    @property
    def acceptance_rate(self) -> float:
        """Average acceptance rate across chains."""

    @property
    def divergences(self) -> int:
        """Number of divergent transitions."""

    def is_converged(self) -> bool:
        """Check if chains have converged."""

    def warnings(self) -> list[str]:
        """Get diagnostic warnings."""

class MCMCResult:
    """Results from MCMC sampling.

    Contains samples, diagnostics, and parameter-specific results.
    All samples are post-warmup and thinned according to config.
    """

    @property
    def samples(self) -> NDArray[np.float64]:
        """Combined samples from all chains (flattened)."""

    @property
    def chains(self) -> list[list[float]]:
        """Samples organized by chain."""

    @property
    def diagnostics(self) -> ChainDiagnostics:
        """Convergence and efficiency diagnostics."""

    @property
    def parameter_samples(self) -> dict[str, NDArray[np.float64]]:
        """Samples for each parameter by name."""

    @property
    def acceptance_rate(self) -> float | None:
        """Overall acceptance rate (if available)."""

    def chain_samples(self, chain_id: int) -> NDArray[np.float64]:
        """Get samples for a specific chain."""

    def mean(self) -> float:
        """Overall posterior mean."""

    def std(self) -> float:
        """Overall posterior standard deviation."""

    def quantiles(self, probs: list[float]) -> list[float]:
        """Compute posterior quantiles."""

    def hdi(self, prob: float) -> tuple[float, float]:
        """Compute highest density interval."""

    @property
    def r_hat(self) -> float:
        """Potential scale reduction factor."""

    @property
    def effective_sample_size(self) -> float:
        """Effective sample size."""

    @property
    def num_chains(self) -> int:
        """Number of chains."""

    def __len__(self) -> int:
        """Total number of samples across all chains."""

class MetropolisHastings:
    """Metropolis-Hastings sampler with optional adaptive multivariate proposals.

    The sampler can operate in three modes:

    1. **Standard MH** (default): Component-wise random walk
       ```python
       sampler = MetropolisHastings(step_size=0.1)
       ```

    2. **Adaptive MH**: Multivariate proposals with covariance learning
       ```python
       sampler = MetropolisHastings(step_size=0.1, adaptive=True)
       ```

    3. **Auto-tuned**: Fully automatic with pilot runs and adaptation
       ```python
       sampler = MetropolisHastings.adaptive()
       ```

    Performance characteristics:
    - Standard: Fastest per-iteration, poor for correlations
    - Adaptive: 40-100% overhead, excellent for correlations
    - Auto-tuned: 120-350% overhead, no manual tuning needed

    Args:
        step_size: Proposal standard deviation (must be positive)
        adaptive: Enable Robust Adaptive Metropolis (RAM) algorithm

    """

    def __init__(self, step_size: float, *, adaptive: bool = False) -> None:
        """Create a new sampler.

        Args:
            step_size: Proposal distribution standard deviation
            adaptive: Enable adaptive multivariate proposals

        Raises:
            ValueError: If step_size is not positive and finite

        """

    @classmethod
    def adaptive(cls) -> "MetropolisHastings":
        """Create an adaptive sampler with automatic tuning.

        This constructor provides full automation:
        1. Runs pilot chains to find optimal step size
        2. Enables multivariate proposals (RAM algorithm)
        3. Adapts step size during warmup
        4. Extends warmup if adaptation unstable

        Use this when:
        - Model complexity is unknown
        - Manual tuning is impractical
        - Development/exploration phase

        Returns:
            Fully configured adaptive sampler

        """

    @property
    def step_size(self) -> float:
        """Get the step size.

        Returns:
            Step size, or 0.0 for auto-tuned samplers

        """

    @property
    def is_adaptive(self) -> bool:
        """Whether adaptive mode is enabled."""

    def sample(self, program: Callable[[MCMCContext], float], config: MCMCConfig) -> MCMCResult:
        """Run MCMC sampling.

        The sampler will:
        1. Initialize chains according to config.init_method
        2. Run warmup iterations (with adaptation if enabled)
        3. Sample from the posterior
        4. Compute diagnostics (R-hat, ESS)

        Args:
            program: Model function taking context, returning observed value
            config: Sampling configuration

        Returns:
            MCMC results with samples and diagnostics

        Raises:
            InferenceError: If sampling fails

        """

# SMC types

class ResamplingMethod:
    """Resampling method enumeration."""

    Systematic: "ResamplingMethod"
    Multinomial: "ResamplingMethod"
    Stratified: "ResamplingMethod"
    Residual: "ResamplingMethod"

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
    def set_num_particles(self, num_particles: int) -> "SMCConfig": ...
    def set_resampling_method(self, method: ResamplingMethod) -> "SMCConfig": ...
    def set_ess_threshold(self, threshold: float) -> "SMCConfig": ...
    def set_seed(self, seed: int) -> "SMCConfig": ...
    @staticmethod
    def create_default() -> "SMCConfig": ...
    @property
    def num_particles(self) -> int: ...
    @property
    def ess_threshold(self) -> float: ...
    @property
    def seed(self) -> int | None: ...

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

class SMC:
    """Sequential Monte Carlo sampler."""

    def __init__(self) -> None: ...
    def run(
        self,
        program: Callable[[SMCContext, float, float | None, int], float],
        observations: list[float],
        config: SMCConfig,
    ) -> SMCResult:
        """Run SMC inference.

        Args:
            program: Model function that takes (context, observation, prev_state, index)
                     prev_state is None for the first observation
            observations: List of observations to process
            config: SMC configuration

        Returns:
            SMC results

        """

    def run_multiple(
        self,
        program: Callable[[SMCContext, float, float | None, int], float],
        observations: list[float],
        config: SMCConfig,
        num_runs: int,
    ) -> list[SMCResult]:
        """Run SMC multiple times with different seeds."""

# Lazy program support

class LazyProgram:
    """Compiled lazy program for use with inference algorithms.

    This represents a probabilistic model that has been compiled from
    a RecordingContext and can be used with NUTS or other samplers.
    """

    @staticmethod
    def from_json(json_spec: str) -> "LazyProgram":
        """Create a lazy program from JSON specification.

        Args:
            json_spec: JSON string with program specification

        Returns:
            Compiled lazy program

        Raises:
            ValueError: If JSON is invalid or program construction fails

        """

    def log_prob(self, params: list[float]) -> float:
        """Compute log probability for given parameters.

        Args:
            params: Parameter values

        Returns:
            Log probability

        Raises:
            ValueError: If parameter count doesn't match

        """

    def gradient(self, params: list[float]) -> tuple[float, list[float]]:
        """Compute log probability and gradient.

        Args:
            params: Parameter values

        Returns:
            Tuple of (log_prob, gradient)

        Raises:
            ValueError: If parameter count doesn't match

        """

    @property
    def num_params(self) -> int:
        """Number of parameters in the model."""

# NUTS module

class NUTSConfig:
    """Configuration for NUTS sampler.

    Args:
        target_accept_prob: Target acceptance probability (default: 0.8)
        max_tree_depth: Maximum tree depth (default: 10)
        step_size: Initial step size (auto-tuned if None)
        adapt_steps: Number of adaptation steps (default: 1000)
        diagonal_mass: Use diagonal mass matrix (default: True)

    """

    def __init__(
        self,
        *,
        target_accept_prob: float = 0.8,
        max_tree_depth: int = 10,
        step_size: float | None = None,
        adapt_steps: int = 1000,
        diagonal_mass: bool = True,
    ) -> None: ...
    @property
    def target_accept_prob(self) -> float: ...
    @target_accept_prob.setter
    def target_accept_prob(self, value: float) -> None: ...
    @property
    def max_tree_depth(self) -> int: ...
    @max_tree_depth.setter
    def max_tree_depth(self, value: int) -> None: ...
    @property
    def step_size(self) -> float | None: ...
    @step_size.setter
    def step_size(self, value: float | None) -> None: ...
    @property
    def adapt_steps(self) -> int: ...
    @adapt_steps.setter
    def adapt_steps(self, value: int) -> None: ...
    @property
    def diagonal_mass(self) -> bool: ...
    @diagonal_mass.setter
    def diagonal_mass(self, value: bool) -> None: ...

class NUTSResults:
    """Results from NUTS sampling.

    Contains samples and diagnostic information from NUTS runs.
    """

    @property
    def samples(self) -> list[list[float]]:
        """Samples as 2D list (iterations x parameters)."""

    @property
    def num_divergent(self) -> int:
        """Number of divergent transitions."""

    @property
    def mean_tree_depth(self) -> float:
        """Mean tree depth across iterations."""

    @property
    def mean_accept_prob(self) -> float:
        """Mean acceptance probability."""

    @property
    def step_sizes(self) -> list[float]:
        """Step size for each iteration."""

    def get_param_means(self) -> list[float]:
        """Get parameter means."""

    def get_param_stds(self) -> list[float]:
        """Get parameter standard deviations."""

class NUTS:
    """No-U-Turn Sampler (NUTS) for efficient Hamiltonian Monte Carlo.

    NUTS automatically tunes trajectory lengths to avoid random walk behavior
    while preserving detailed balance.
    """

    @property
    def num_params(self) -> int:
        """Number of parameters in the model."""

    @classmethod
    def from_lazy_program(cls, lazy_program: LazyProgram, config: NUTSConfig | None = None) -> "NUTS":
        """Create NUTS sampler from a lazy program.

        Args:
            lazy_program: Compiled lazy program
            config: NUTS configuration (uses defaults if None)

        Returns:
            Configured NUTS sampler

        """

    def sample(
        self,
        warmup: int,
        samples: int,
        initial: list[float] | None = None,
    ) -> NUTSResults:
        """Run NUTS sampling.

        Args:
            warmup: Number of warmup iterations
            samples: Number of samples to collect
            initial: Initial parameter values (random if None)

        Returns:
            NUTS sampling results

        Raises:
            RuntimeError: If sampling fails

        """

# Context manager

class scope:  # noqa: N801
    """Context manager for hierarchical scoping."""

    def __init__(self, ctx: Context, name: str) -> None: ...
    def __enter__(self) -> None: ...
    def __exit__(self, *args: Any) -> None: ...
