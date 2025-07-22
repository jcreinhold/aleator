# Aleator Python Bindings

Python bindings for [Aleator](https://github.com/your-org/aleator), a probabilistic programming library implemented in Rust. These bindings provide a high-performance, type-safe interface for Bayesian inference with MCMC sampling.

## Features

- **High Performance**: Leverages Rust's speed with minimal Python overhead
- **Type Safe**: Full type hints and mypy compatibility
- **NumPy Integration**: Zero-copy operations with NumPy arrays
- **Complete Distribution Set**: Normal, Beta, Uniform, Gamma, Bernoulli, Categorical
- **MCMC Inference**: Metropolis-Hastings with convergence diagnostics
- **Parallel Chains**: Multi-chain MCMC with automatic parallelization
- **Rich Diagnostics**: R-hat, ESS, acceptance rates, and convergence warnings

## Installation

```bash
pip install aleator-py
```

Or build from source with [maturin](https://github.com/PyO3/maturin):

```bash
# Install Rust toolchain if needed
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Clone and build
git clone https://github.com/your-org/aleator
cd aleator/aleator-py
pip install maturin
maturin develop --release
```

## Quick Start

```python
import aleator_py as aleator
import numpy as np


# Define a simple model
def coin_flip_model(ctx):
    # Prior: uniform belief about coin fairness
    backend = ctx.backend()
    p = ctx.sample("p", aleator.beta(backend, 1.0, 1.0))

    # Observed data: 7 heads, 3 tails
    flips = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    for i, flip in enumerate(flips):
        ctx.observe(f"flip_{i}", aleator.bernoulli(backend, p), float(flip))

    return p


# Run MCMC inference
sampler = aleator.MetropolisHastings(step_size=0.1)
config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000)
result = sampler.sample(coin_flip_model, config)

# Analyze results
print(f"Posterior mean: {result.mean():.3f}")
print(f"95% HDI: {result.hdi(0.95)}")
print(f"R-hat: {result.diagnostics.r_hat:.3f}")
```

## Usage Guide

### Distributions

Create and use probability distributions:

```python
# Create a backend
backend = aleator.NativeBackend()

# Continuous distributions
normal = aleator.normal(backend, mean=0.0, std=1.0)
beta = aleator.beta(backend, alpha=2.0, beta=2.0)
uniform = aleator.uniform(backend, low=0.0, high=10.0)
gamma = aleator.gamma(backend, shape=2.0, rate=1.0)

# Discrete distributions
bernoulli = aleator.bernoulli(backend, p=0.7)
categorical = aleator.categorical(backend, probs=[0.2, 0.5, 0.3])

# Sampling
single_sample = normal.sample()
multiple_samples = normal.sample_n(1000, seed=42)

# Log probabilities
log_p = normal.log_prob(0.0)
log_p_batch = normal.log_prob_batch(np.array([-1, 0, 1]))
```

### Context-based Modeling

Build probabilistic models using the Context API:

```python
def hierarchical_model(ctx):
    backend = ctx.backend()

    # Hyperprior
    group_mean = ctx.sample("group_mean", aleator.normal(backend, 0.0, 10.0))
    group_std = ctx.sample("group_std", aleator.gamma(backend, 2.0, 2.0))

    # Individual parameters
    n_individuals = 10
    for i in range(n_individuals):
        theta_i = ctx.sample(
            f"theta_{i}", aleator.normal(backend, group_mean, group_std)
        )

        # Observations for individual i
        for j, obs in enumerate(observations[i]):
            ctx.observe(f"obs_{i}_{j}", aleator.normal(backend, theta_i, 1.0), obs)

    return group_mean
```

### MCMC Inference

Configure and run MCMC sampling:

```python
# Create sampler
mh = aleator.MetropolisHastings(step_size=0.5)

# Configure MCMC
config = aleator.MCMCConfig(
    chains=4,  # Number of parallel chains
    warmup=1000,  # Warmup iterations per chain
    samples=2000,  # Post-warmup samples per chain
    thin=1,  # Thinning interval
    seed=42,  # Random seed for reproducibility
    init_method=aleator.from_prior(),  # Initialization strategy
)

# Run sampling
result = mh.sample(model_function, config)
```

### Analyzing Results

Work with MCMC results:

```python
# Basic statistics
mean = result.mean()
std = result.std()
quantiles = result.quantiles([0.025, 0.5, 0.975])
hdi_low, hdi_high = result.hdi(0.95)

# Access raw samples
all_samples = result.samples  # Combined from all chains
individual_chains = result.chains  # List of chain arrays

# Convergence diagnostics
diag = result.diagnostics
print(f"R-hat: {diag.r_hat}")
print(f"ESS: {diag.ess}")
print(f"Acceptance rate: {diag.acceptance_rate}")

if not diag.is_converged():
    for warning in diag.warnings():
        print(f"Warning: {warning}")
```

## API Reference

### Core Classes

- `Context`: Execution context for probabilistic programs
- `ExecutionTrace`: Record of all sample/observe operations
- `TraceSite`: Individual sample or observation site

### Distributions

- `Normal(mean, std)`: Normal/Gaussian distribution
- `Beta(alpha, beta)`: Beta distribution
- `Uniform(low, high)`: Continuous uniform distribution
- `Gamma(shape, rate)`: Gamma distribution
- `Bernoulli(p)`: Bernoulli distribution
- `Categorical(probs)`: Categorical distribution

### MCMC

- `MetropolisHastings(step_size)`: MH sampler
- `MCMCConfig(...)`: MCMC configuration
- `MCMCResult`: Container for samples and diagnostics
- `ChainDiagnostics`: Convergence metrics

### Initialization Methods

- `from_prior()`: Initialize from prior distribution
- `from_value(values)`: Initialize from specific values
- `jittered(scale)`: Initialize with random jitter

## Performance Notes

The bindings are optimized for performance:

1. **GIL Release**: Long-running operations release the Python GIL
2. **Zero-Copy**: NumPy arrays are handled without copying data
3. **Parallel Chains**: Multiple chains run in parallel using Rust threads
4. **Vectorization**: Batch operations avoid Python loops

### Float Precision

The Python bindings use 64-bit floating point (f64/float64) exclusively for maximum precision and compatibility with NumPy's default dtype. Users requiring 32-bit float support for memory-constrained applications should use the Rust API directly, which provides full generic float support.

## Development

This package is built with [maturin](https://github.com/PyO3/maturin) and PyO3.

### Building

```bash
# Development build
maturin develop

# Release build
maturin develop --release

# Build wheel
maturin build --release
```

### Testing

```bash
# Run tests
pytest tests/

# With coverage
pytest tests/ --cov=aleator_py
```

### Type Checking

```bash
mypy aleator_py/
```

## License

Same as the main Aleator project.
