"""Python bindings for Aleator probabilistic programming library."""


from ._aleator_py import (
    ChainDiagnostics,
    Context,
    ExecutionTrace,
    MCMCConfig,
    MCMCResult,
    Normal,
    SimpleScalar,
    forward_sample,
    run_mcmc,
)
import numpy as np
from importlib import metadata


__version__ = metadata.version("aleator-py")
__all__ = [
    "ChainDiagnostics",
    "Context",
    "ExecutionTrace",
    "MCMCConfig",
    "MCMCResult",
    "Normal",
    "SimpleScalar",
    "forward_sample",
    "run_mcmc",
]


def create_normal(mean: float, std: float) -> Normal:
    """Create a Normal distribution.

    Args:
        mean: Mean of the distribution
        std: Standard deviation of the distribution

    Returns:
        Normal distribution instance

    Raises:
        ValueError: If std <= 0

    """
    if std <= 0:
        msg = f"Standard deviation must be positive, got {std}"
        raise ValueError(msg)
    return Normal(mean, std)


def create_mcmc_config(
    *,
    chains: int = 4,
    warmup: int = 1000,
    samples: int = 1000,
    thin: int = 1,
    seed: int | None = None,
) -> MCMCConfig:
    """Create MCMC configuration with validation.

    Args:
        chains: Number of parallel chains
        warmup: Number of warmup iterations
        samples: Number of sampling iterations
        thin: Thinning factor
        seed: Random seed for reproducibility

    Returns:
        Validated MCMC configuration

    Raises:
        ValueError: If any parameter is invalid

    """
    if chains <= 0:
        msg = f"Number of chains must be positive, got {chains}"
        raise ValueError(msg)
    if warmup <= 0:
        msg = f"Warmup iterations must be positive, got {warmup}"
        raise ValueError(msg)
    if samples <= 0:
        msg = f"Sample iterations must be positive, got {samples}"
        raise ValueError(msg)
    if thin <= 0:
        msg = f"Thin factor must be positive, got {thin}"
        raise ValueError(msg)

    config = MCMCConfig(chains, warmup, samples, thin, seed)
    config.validate()
    return config


def compute_diagnostics(chains: list[np.ndarray]) -> ChainDiagnostics:
    """Compute convergence diagnostics for MCMC chains.

    Args:
        chains: List of 1D numpy arrays containing samples from each chain

    Returns:
        Chain diagnostics including R-hat, ESS, etc.

    Raises:
        ValueError: If chains are empty or invalid

    """
    if not chains:
        msg = "At least one chain is required"
        raise ValueError(msg)

    if not all(len(chain) > 0 for chain in chains):
        msg = "All chains must be non-empty"
        raise ValueError(msg)

    chain_lengths = [len(chain) for chain in chains]
    if len(set(chain_lengths)) > 1:
        msg = f"All chains must have the same length, got {chain_lengths}"
        raise ValueError(msg)

    return ChainDiagnostics.compute(chains)
