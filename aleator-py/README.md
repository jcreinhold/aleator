# Aleator Python Bindings

High-performance Python bindings for [Aleator](https://github.com/your-org/aleator), a scalar-first probabilistic programming library implemented in Rust. These bindings provide direct access to optimized sampling algorithms with minimal overhead.

## Features

- **Scalar-First Performance**: Direct f64 operations for minimal overhead
- **Type Safe**: Full type hints and mypy compatibility for Python 3.13+
- **Optimized Algorithms**: Ziggurat (normal), Marsaglia-Tsang (gamma), Johnk's (beta)
- **Complete Distribution Set**: Normal, Beta, Uniform, Gamma, Bernoulli, Categorical
- **MCMC Inference**: Metropolis-Hastings with R̂ convergence diagnostics
- **Parallel Chains**: Multi-chain MCMC with automatic parallelization
- **Zero Allocations**: All operations work with stack-allocated values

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
import aleator

# Define a simple model
def coin_flip_model(ctx):
    # Prior: uniform belief about coin fairness
    p = ctx.sample("p", aleator.beta(1.0, 1.0))
    
    # Observed data: 7 heads, 3 tails
    flips = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    for i, flip in enumerate(flips):
        ctx.observe(f"flip_{i}", aleator.bernoulli(p), float(flip))

# Run MCMC inference
mcmc = aleator.MetropolisHastings(
    coin_flip_model,
    aleator.MCMCConfig(num_samples=10000, warmup=1000, num_chains=4)
)
result = mcmc.run({})

# Analyze results
print(f"Posterior mean of p: {result.summary()['p']['mean']:.3f}")
print(f"R-hat: {result.diagnostics.rhat['p']:.3f}")
```

## Usage Guide

### Distributions

Create and use probability distributions with scalar-first API:

```python
# Continuous distributions - direct factory functions
normal = aleator.normal(0.0, 1.0)        # mean=0, std=1
beta = aleator.beta(2.0, 2.0)           # alpha=2, beta=2
uniform = aleator.uniform(0.0, 10.0)    # low=0, high=10
gamma = aleator.gamma(2.0, 1.0)         # shape=2, rate=1

# Discrete distributions
bernoulli = aleator.bernoulli(0.7)                      # p=0.7
categorical = aleator.categorical([0.2, 0.5, 0.3])      # probs

# Sampling - returns scalar float directly
sample = normal.sample()                 # Minimal overhead
sample_seeded = normal.sample(seed=42)   # Deterministic

# Log probabilities - direct f64 operations
log_p = normal.log_prob(0.0)            # Fast computation
```

### Context-based Modeling

Build probabilistic models using the Context API:

```python
def hierarchical_model(ctx):
    # Hyperpriors - direct scalar values
    group_mean = ctx.sample("group_mean", aleator.normal(0.0, 10.0))
    group_std = ctx.sample("group_std", aleator.gamma(2.0, 2.0))
    
    # Individual parameters
    n_individuals = 10
    for i in range(n_individuals):
        # Sample individual effect - note group_std is used directly
        theta_i = ctx.sample(f"theta_{i}", aleator.normal(group_mean, group_std))
        
        # Observations for individual i
        for j, obs in enumerate(observations[i]):
            ctx.observe(f"obs_{i}_{j}", aleator.normal(theta_i, 1.0), obs)
```

### MCMC Inference

Configure and run MCMC sampling:

```python
# Configure MCMC
config = aleator.MCMCConfig(
    num_samples=10000,     # Post-warmup samples per chain
    warmup=1000,          # Warmup iterations per chain
    num_chains=4,         # Number of parallel chains
    seed=42,              # Random seed for reproducibility
    progress_bar=True,    # Show sampling progress
)

# Create sampler and run
mcmc = aleator.MetropolisHastings(model_function, config)
result = mcmc.run({})  # Empty dict for models without data

# Or with observed data
data = {"observations": [1.2, 0.8, 1.5, 0.9]}
result = mcmc.run(data)
```

### Analyzing Results

Work with MCMC results:

```python
# Summary statistics for all parameters
summary = result.summary()
for param, stats in summary.items():
    print(f"{param}: mean={stats['mean']:.3f}, std={stats['std']:.3f}")
    print(f"  95% CI: [{stats['2.5%']:.3f}, {stats['97.5%']:.3f}]")

# Access raw samples as dict of arrays
samples = result.samples  # Dict[str, List[float]]

# Convergence diagnostics
diag = result.diagnostics
for param, rhat in diag.rhat.items():
    print(f"{param}: R-hat={rhat:.3f}, ESS={diag.ess[param]:.0f}")

print(f"Overall acceptance rate: {diag.acceptance_rate:.2%}")

# Check convergence
if max(diag.rhat.values()) > 1.01:
    print("Warning: Chains may not have converged (R-hat > 1.01)")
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

The bindings are optimized for scalar-first performance:

1. **Direct Operations**: All distributions return f64 scalars directly
2. **Optimized Algorithms**: 
   - Normal: Ziggurat algorithm for fast sampling
   - Gamma: Marsaglia-Tsang method
   - Beta: Johnk's method for α,β < 1, gamma ratio otherwise
3. **Zero Allocations**: Stack-based operations throughout
4. **Parallel Chains**: Multiple chains run in parallel using Rust threads
5. **GIL Management**: Long operations release the GIL with periodic signal checks

Run the benchmarks with `pytest benchmarks/` to measure performance on your system.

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
