"""Type stubs for aleator - Deep API for probabilistic programming."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, Protocol

__version__: str

# ============================================================================
# Type-checking only definitions
# These are not available at runtime but provide IDE support and type safety
# ============================================================================

if TYPE_CHECKING:
    # Distribution Protocol for type checking
    class Distribution(Protocol):
        """Protocol for all probability distributions."""

        def sample(self, seed: int | None = None) -> float:
            """Sample from the distribution."""
            ...

        def log_prob(self, value: float) -> float:
            """Compute log probability of a value."""
            ...

    # Type aliases for better IDE support (not available at runtime)
    type AnyDistribution = Any  # In practice: Normal | Beta | Uniform | Gamma | Bernoulli | Categorical
    type SampleFunction = Callable[[str, Any], float]
    type ObserveFunction = Callable[[str, Any, float], None]
    type MCMCModel = Callable[[SampleFunction, ObserveFunction], float]
    type SMCModel = Callable[[SampleFunction, ObserveFunction, float, float | None, int], float]
    type AlgorithmType = Literal["auto", "metropolis", "nuts"]
    type ResamplingType = Literal["systematic", "multinomial", "stratified", "residual"]

# ============================================================================
# Runtime-available functions
# These match what's actually exported by the Rust module
# ============================================================================

def normal(mean: float, std: float) -> Any:
    """Create a Normal distribution.

    Args:
        mean: Mean of the distribution
        std: Standard deviation (must be positive)

    Returns:
        Normal distribution object with sample() and log_prob() methods

    Raises:
        ValueError: If std <= 0

    """

def beta(alpha: float, beta: float) -> Any:
    """Create a Beta distribution.

    Args:
        alpha: First shape parameter (must be positive)
        beta: Second shape parameter (must be positive)

    Returns:
        Beta distribution object with sample() and log_prob() methods

    Raises:
        ValueError: If alpha <= 0 or beta <= 0

    """

def uniform(low: float, high: float) -> Any:
    """Create a Uniform distribution.

    Args:
        low: Lower bound (inclusive)
        high: Upper bound (exclusive)

    Returns:
        Uniform distribution object with sample() and log_prob() methods

    Raises:
        ValueError: If low >= high

    """

def gamma(shape: float, rate: float) -> Any:
    """Create a Gamma distribution.

    Args:
        shape: Shape parameter (must be positive)
        rate: Rate parameter (must be positive)

    Returns:
        Gamma distribution object with sample() and log_prob() methods

    Raises:
        ValueError: If shape <= 0 or rate <= 0

    """

def bernoulli(p: float) -> Any:
    """Create a Bernoulli distribution.

    Args:
        p: Probability of success (must be in [0, 1])

    Returns:
        Bernoulli distribution object with sample() and log_prob() methods

    Raises:
        ValueError: If p not in [0, 1]

    """

def categorical(probs: list[float]) -> Any:
    """Create a Categorical distribution.

    Args:
        probs: Probabilities for each category (must sum to 1)

    Returns:
        Categorical distribution object with sample() and log_prob() methods

    Raises:
        ValueError: If probs don't sum to 1 or any prob < 0

    """

def mcmc(
    model: Callable[[Callable[[str, Any], float], Callable[[str, Any, float], None]], float],
    *,
    samples: int = 1000,
    chains: int = 4,
    warmup: int | None = None,
    thin: int = 1,
    seed: int | None = None,
    algorithm: Literal["auto", "metropolis", "nuts"] = "auto",
    step_size: float = 0.1,
    adaptive: bool | None = None,
) -> Any:
    """Run MCMC inference with automatic algorithm selection.

    Args:
        model: Model function that receives (sample, observe) callbacks and returns a float
        samples: Number of samples per chain (default: 1000)
        chains: Number of parallel chains (default: 4)
        warmup: Warmup iterations (default: same as samples)
        thin: Thinning interval (default: 1)
        seed: Random seed for reproducibility
        algorithm: Algorithm selection - "auto", "metropolis", or "nuts" (default: "auto")
        step_size: Step size for Metropolis-Hastings (default: 0.1)
        adaptive: Enable adaptive step size (default: True for "auto")

    Returns:
        MCMCResult with samples, chains, diagnostics, mean(), std(), and quantiles() methods

    Raises:
        ValueError: If invalid algorithm or parameters
        RuntimeError: If sampling fails

    Example:
        >>> def model(sample, observe):
        ...     mu = sample("mu", aleator.normal(0, 10))
        ...     observe("y", aleator.normal(mu, 1), data)
        ...     return mu
        >>> result = aleator.mcmc(model, samples=2000, chains=4)

    """

def nuts(
    model: Callable[[Callable[[str, Any], float], Callable[[str, Any, float], None]], float],
    *,
    samples: int = 1000,
    chains: int = 1,
    warmup: int = 500,
    seed: int | None = None,
    initial: list[float] | None = None,
    target_accept: float = 0.8,
    max_depth: int = 10,
    diagonal_mass: bool = True,
) -> Any:
    """Run NUTS (No-U-Turn Sampler) inference.

    Args:
        model: Model function that receives (sample, observe) callbacks and returns a float
        samples: Number of samples to draw (default: 1000)
        chains: Number of parallel chains (default: 1)
        warmup: Number of warmup iterations (default: 500)
        seed: Random seed for reproducibility
        initial: Initial parameter values
        target_accept: Target acceptance probability (default: 0.8)
        max_depth: Maximum tree depth (default: 10)
        diagonal_mass: Use diagonal mass matrix (default: True)

    Returns:
        NUTSResults with samples, chains, diagnostics (including divergences, r_hat, ess)

    Raises:
        ValueError: If invalid parameters
        RuntimeError: If gradient computation fails

    Example:
        >>> def model(sample, observe):
        ...     mu = sample("mu", aleator.normal(0, 10))
        ...     sigma = sample("sigma", aleator.gamma(2, 2))
        ...     observe("y", aleator.normal(mu, sigma), data)
        ...     return mu
        >>> result = aleator.nuts(model, samples=1000, chains=4)

    """

def smc(
    program: Callable[
        [Callable[[str, Any], float], Callable[[str, Any, float], None], float, float | None, int], float
    ],
    observations: list[float],
    *,
    particles: int = 1000,
    resampling: Literal["systematic", "multinomial", "stratified", "residual"] = "systematic",
    ess_threshold: float = 0.5,
    seed: int | None = None,
) -> Any:
    """Run Sequential Monte Carlo inference.

    Args:
        program: Model function that receives (sample, observe, observation, prev_state, index)
        observations: Sequence of observations to process
        particles: Number of particles (default: 1000)
        resampling: Resampling method - "systematic", "multinomial", "stratified", or "residual"
        ess_threshold: ESS threshold for resampling (default: 0.5)
        seed: Random seed for reproducibility

    Returns:
        SMCResult with particles, weights, log_evidence, and ess attributes

    Raises:
        ValueError: If invalid resampling method or parameters
        RuntimeError: If SMC fails

    Example:
        >>> def model(sample, observe, observation, prev_state, index):
        ...     if prev_state is None:
        ...         state = sample("x_0", aleator.normal(0, 1))
        ...     else:
        ...         state = sample(f"x_{index}", aleator.normal(prev_state, 0.1))
        ...     observe(f"y_{index}", aleator.normal(state, 0.5), observation)
        ...     return state
        >>> observations = [0.5, 0.8, 1.0, 1.2, 0.9]
        >>> result = aleator.smc(model, observations, particles=1000)

    """

def scope[T](ctx: T, name: str) -> T:
    """Create a model scope/context.

    Args:
        ctx: Context to scope
        name: Name of the scope

    Returns:
        Scoped context

    Note:
        This is primarily for internal use and advanced model structuring.

    """

# ============================================================================
# Exported names - must match runtime __all__
# ============================================================================

__all__ = [
    # Factory functions
    "normal",
    "beta",
    "uniform",
    "gamma",
    "bernoulli",
    "categorical",
    # Inference functions
    "mcmc",
    "nuts",
    "smc",
    # Utility
    "scope",
]
