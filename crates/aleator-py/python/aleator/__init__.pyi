"""Type stubs for aleator - Deep API for probabilistic programming."""

from typing import Any

__version__: str

# Distribution factory functions
def normal(mean: float, std: float) -> Any:
    """Create a Normal distribution.

    Args:
        mean: Mean of the distribution
        std: Standard deviation (must be positive)

    Returns:
        Normal distribution object

    """

def beta(alpha: float, beta: float) -> Any:
    """Create a Beta distribution.

    Args:
        alpha: First shape parameter (must be positive)
        beta: Second shape parameter (must be positive)

    Returns:
        Beta distribution object

    """

def uniform(low: float, high: float) -> Any:
    """Create a Uniform distribution.

    Args:
        low: Lower bound (inclusive)
        high: Upper bound (exclusive)

    Returns:
        Uniform distribution object

    """

def gamma(shape: float, rate: float) -> Any:
    """Create a Gamma distribution.

    Args:
        shape: Shape parameter (must be positive)
        rate: Rate parameter (must be positive)

    Returns:
        Gamma distribution object

    """

def bernoulli(p: float) -> Any:
    """Create a Bernoulli distribution.

    Args:
        p: Probability of success (must be in [0, 1])

    Returns:
        Bernoulli distribution object

    """

def categorical(probs: list[float]) -> Any:
    """Create a Categorical distribution.

    Args:
        probs: Probabilities for each category (must sum to 1)

    Returns:
        Categorical distribution object

    """

# Sampling functions
def mcmc(
    model: Any,
    *,
    samples: int = 1000,
    chains: int = 4,
    warmup: int | None = None,
    thin: int = 1,
    seed: int | None = None,
    algorithm: str = "auto",
    step_size: float = 0.1,
    adaptive: bool | None = None,
) -> Any:
    """Run MCMC inference with automatic algorithm selection.

    Args:
        model: Model program (callable with signature: (sample, observe) -> float)
        samples: Number of samples per chain (default: 1000)
        chains: Number of parallel chains (default: 4)
        warmup: Warmup iterations (default: same as samples)
        thin: Thinning interval (default: 1)
        seed: Random seed for reproducibility
        algorithm: Algorithm selection - "auto", "metropolis", or "nuts" (default: "auto")
        step_size: Step size for Metropolis-Hastings (default: 0.1)
        adaptive: Enable adaptive step size (default: True for "auto")

    Returns:
        MCMCResult with samples and diagnostics

    """

def nuts(
    model: Any,
    *,
    samples: int = 1000,
    warmup: int = 500,
    seed: int | None = None,
    initial: list[float] | None = None,
    target_accept: float = 0.8,
    max_depth: int = 10,
    diagonal_mass: bool = True,
) -> Any:
    """Run NUTS (No-U-Turn Sampler) inference.

    Args:
        model: Model program (callable with signature: (sample, observe) -> float)
        samples: Number of samples to draw (default: 1000)
        warmup: Number of warmup iterations (default: 500)
        seed: Random seed for reproducibility
        initial: Initial parameter values
        target_accept: Target acceptance probability (default: 0.8)
        max_depth: Maximum tree depth (default: 10)
        diagonal_mass: Use diagonal mass matrix (default: True)

    Returns:
        NUTSResults with samples and diagnostics

    """

def smc(
    program: Any,
    observations: list[float],
    *,
    particles: int = 1000,
    resampling: str = "systematic",
    ess_threshold: float = 0.5,
    seed: int | None = None,
) -> Any:
    """Run Sequential Monte Carlo inference.

    Args:
        program: Model program (callable with signature: (sample, observe, observation, prev_state, index) -> float)
        observations: Sequence of observations to process
        particles: Number of particles (default: 1000)
        resampling: Resampling method - "systematic", "multinomial", "stratified", or "residual" (default: "systematic")
        ess_threshold: ESS threshold for resampling (default: 0.5)
        seed: Random seed for reproducibility

    Returns:
        SMCResult with particles and weights

    """

# Scope helper
def scope(ctx: Any, name: str) -> Any:
    """Create a model scope/context.

    Args:
        ctx: Context to scope
        name: Name of the scope

    Returns:
        Context manager for model definition

    """

# Public API
__all__ = [
    # Distribution factories (6)
    "normal",
    "beta",
    "uniform",
    "gamma",
    "bernoulli",
    "categorical",
    # Sampling functions (3)
    "mcmc",
    "nuts",
    "smc",
    # Scope helper (1)
    "scope",
]
