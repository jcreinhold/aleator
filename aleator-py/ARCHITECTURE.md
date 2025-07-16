# Aleator Python Bindings Architecture

## Overview

This document outlines the complete Python API architecture for Aleator, designed to enable comprehensive MCMC benchmarking against CmdStanPy and Pyro.

## Core Components

### 1. Context System

- `Context`: Main execution context for probabilistic programs
  - `sample(name: str, distribution: Distribution) -> float`
  - `observe(name: str, distribution: Distribution, value: float) -> None`
  - `sample_batch(names: List[str], distribution: Distribution) -> np.ndarray`
  - `observe_batch(names: List[str], distribution: Distribution, values: np.ndarray) -> None`
  - `trace() -> ExecutionTrace`
  - `with_seed(seed: int) -> Context`

### 2. Distributions

Complete set with NumPy integration:

- **Continuous**: Normal, Beta, Uniform, Gamma
- **Discrete**: Bernoulli, Categorical
- All support:
  - `sample() -> float`
  - `sample_n(size: int, seed: Optional[int]) -> np.ndarray`
  - `log_prob(value: float) -> float`
  - `log_prob_batch(values: np.ndarray) -> np.ndarray`

### 3. MCMC Infrastructure

- `MCMCConfig`: Configuration with builder pattern
  - `chains: int = 4`
  - `warmup: int = 1000`
  - `samples: int = 1000`
  - `thin: int = 1`
  - `seed: Optional[int] = None`
  - `init_method: InitMethod`

- `InitMethod`: Enum for initialization strategies
  - `FromPrior`
  - `FromValue(values: List[float])`
  - `Jittered(scale: float)`

- `MetropolisHastings`: MCMC sampler
  - `__init__(step_size: float)`
  - `sample(program: Callable[[Context], float], config: MCMCConfig) -> MCMCResult`
  - `step_size: float` (property)

### 4. Results and Diagnostics

- `MCMCResult`: Rich result object
  - `samples: np.ndarray` - Combined samples from all chains
  - `chains: List[np.ndarray]` - Individual chain samples
  - `diagnostics: ChainDiagnostics`
  - Statistical methods:
    - `mean() -> float`
    - `std() -> float`
    - `quantiles(q: List[float]) -> np.ndarray`
    - `hdi(prob: float = 0.94) -> Tuple[float, float]`
    - `plot_trace() -> matplotlib.Figure`
    - `plot_posterior() -> matplotlib.Figure`

- `ChainDiagnostics`: Convergence metrics
  - `r_hat: float` - Gelman-Rubin statistic
  - `ess: float` - Effective sample size
  - `ess_per_second: float`
  - `acceptance_rate: float`
  - `divergences: int`
  - `is_converged() -> bool`
  - `warnings() -> List[str]`

### 5. Execution Trace

- `ExecutionTrace`: Program execution history
  - `sites: List[TraceSite]`
  - `total_log_prob() -> float`
  - `get_site(address: str) -> Optional[TraceSite]`

- `TraceSite`: Individual sample/observe site
  - `address: str`
  - `value: float`
  - `log_prob: float`
  - `is_observed: bool`

## Performance Optimizations

### GIL Management

- Release GIL during:
  - MCMC sampling loops
  - Log probability computations
  - Distribution sampling
  - Parallel chain execution

### Memory Efficiency

- Zero-copy NumPy array operations
- Pre-allocated buffers for samples
- Efficient Rust-Python data transfer

### Parallel Execution

- Parallel MCMC chains using Rust threads
- Vectorized distribution operations
- Batch sampling/observation support

## Type Safety

### Python Type Hints

```python
from typing import Callable, Optional, List, Tuple, Union
import numpy as np
from numpy.typing import NDArray

def sample(
    program: Callable[[Context], float],
    config: MCMCConfig
) -> MCMCResult:
    ...
```

### Runtime Validation

- Parameter bounds checking
- Distribution support validation
- Numerical stability checks

## Error Handling

Map Aleator errors to Python exceptions:

- `ContextError` -> `RuntimeError` or `KeyError`
- `InferenceError` -> `ValueError` or `RuntimeError`
- `DistributionError` -> `ValueError`
- Numerical errors -> `FloatingPointError`

## Benchmarking Interface

Designed for easy comparison with Stan/Pyro:

```python
# Aleator
import aleator
ctx = aleator.Context()
theta = ctx.sample("theta", aleator.beta(1.0, 1.0))
ctx.observe("obs", aleator.bernoulli(theta), data)

# Equivalent Pyro
import pyro
theta = pyro.sample("theta", dist.Beta(1.0, 1.0))
pyro.sample("obs", dist.Bernoulli(theta), obs=data)
```

## Future Extensions

Architecture supports:

- HMC/NUTS samplers
- Variational inference
- Autodiff integration
- Custom distributions
- Model composition
