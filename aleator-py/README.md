# Aleator Python Bindings

Fast, simple probabilistic programming for Python. Direct access to Rust's performance with a Pythonic API.

## Design Philosophy

Aleator follows three core principles:

**Scalar-First Design**: Direct f64 operations throughout - no backends, no tensors, just fast floating-point math optimized for the common case of scalar parameters.

**Minimal API Surface**: Factory functions and contexts provide the primary interface. Every abstraction does one thing well.

**Performance Without Compromise**: Zero-cost abstractions with Rust's memory safety. Address interning system provides 6.9x MCMC speedup over naive implementations.

## Installation

```bash
pip install aleator
```

## Quick Start

```python
import aleator
import numpy as np

# Simple coin flip inference
def coin_model(ctx):
    # Prior: uniform belief about coin fairness
    p = ctx.sample("p", aleator.beta(1.0, 1.0))

    # Observed flips: 7 heads, 3 tails
    flips = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]

    # Likelihood: observe each flip
    for i, flip in enumerate(flips):
        ctx.observe(f"flip_{i}", aleator.bernoulli(p), float(flip))

    return p  # Return parameter of interest

# Configure MCMC with parallel chains
config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000, seed=42)
sampler = aleator.MetropolisHastings(step_size=0.1)

# Run inference
result = sampler.sample(coin_model, config)

# Analyze results
posterior_mean = np.mean(result.samples)
print(f"Posterior mean: {posterior_mean:.3f}")

# Check convergence
diag = result.diagnostics
print(f"R-hat: {diag.r_hat:.3f} (< 1.01 is good)")
print(f"ESS: {diag.ess:.0f}")
print(f"Acceptance rate: {diag.acceptance_rate:.3f}")
```

## Core Concepts

### Distributions

Direct, simple constructors:

```python
# Continuous
normal = aleator.normal(mean=0, std=1)
beta = aleator.beta(alpha=2, beta=5)
uniform = aleator.uniform(low=0, high=10)
gamma = aleator.gamma(shape=2, rate=1)

# Discrete
bernoulli = aleator.bernoulli(p=0.7)
categorical = aleator.categorical(probs=[0.2, 0.5, 0.3])

# Direct sampling - returns float
sample = normal.sample()  # No tensors, just a number
```

### Context API

Thread-safe execution context for probabilistic programs:

```python
def sensor_calibration(ctx):
    # Sample true temperature from prior
    true_temp = ctx.sample("temperature", aleator.normal(20.0, 2.0))

    # Model measurement noise
    noise = ctx.sample("noise", aleator.gamma(2.0, 1.0))

    # Observe sensor readings
    ctx.observe("sensor_1", aleator.normal(true_temp, noise), 19.8)
    ctx.observe("sensor_2", aleator.normal(true_temp, noise), 20.1)
    ctx.observe("sensor_3", aleator.normal(true_temp, noise), 20.3)

    return true_temp

# Hierarchical addressing for complex models
def hierarchical_model(ctx):
    with aleator.scope(ctx, "group_1"):
        x1 = ctx.sample("x", aleator.normal(0.0, 1.0))

    with aleator.scope(ctx, "group_2"):
        x2 = ctx.sample("x", aleator.normal(0.0, 1.0))

    return x1 + x2
```

### MCMC Inference

Metropolis-Hastings sampler optimized for single-threaded performance:

```python
# Configure MCMC
config = aleator.MCMCConfig(
    chains=4,        # Parallel chains for R-hat diagnostics
    warmup=1000,     # Burn-in samples
    samples=5000,    # Samples per chain
    seed=42,         # Reproducible results
    thin=1           # No thinning by default
)

# Create sampler with step size tuning
sampler = aleator.MetropolisHastings(step_size=0.1)

# Adaptive step size
if result.diagnostics.acceptance_rate < 0.2:
    sampler.step_size *= 0.8  # Decrease step size
elif result.diagnostics.acceptance_rate > 0.6:
    sampler.step_size *= 1.2  # Increase step size

# Run inference
result = sampler.sample(my_model, config)

# Rich diagnostics
print(f"R-hat: {result.diagnostics.r_hat:.3f}")       # < 1.01 for convergence
print(f"ESS: {result.diagnostics.ess:.0f}")           # Effective sample size
print(f"ESS/sec: {result.diagnostics.ess_per_second:.0f}")
print(f"Divergences: {result.diagnostics.divergences}") # Should be 0
```

## Real-World Examples

### Anomaly Detection

```python
def anomaly_detector(history):
    """Check if latest value is anomalous"""
    mean = np.mean(history[:-1])
    std = np.std(history[:-1])

    # How likely is the latest value?
    dist = aleator.normal(mean, std)
    log_prob = dist.log_prob(history[-1])

    # Very unlikely = anomaly
    return log_prob < -6  # ~0.0025 probability
```

### Service Reliability

```python
def estimate_uptime(ctx, outages):
    # Prior: most services are reliable
    mtbf = ctx.sample("mtbf", aleator.gamma(100, 1))  # Mean time between failures

    # Observe outage intervals
    for i, interval in enumerate(outages):
        ctx.observe(f"interval_{i}", aleator.exponential(1 / mtbf), interval)

    return mtbf


# Estimate from data
sampler = aleator.MetropolisHastings(estimate_uptime, samples=5_000)
result = sampler.run([24, 48, 12, 96, 36])  # Hours between outages

print(f"Expected uptime: {result.mean('mtbf'):.1f} hours")
```

### Capacity Planning

```python
def capacity_model(ctx, usage_data):
    # Model parameters
    base_load = ctx.sample("base", aleator.normal(50, 10))
    peak_factor = ctx.sample("peak", aleator.gamma(2, 1))
    noise = ctx.sample("noise", aleator.gamma(2, 1))

    # Observe usage patterns
    for t, usage in enumerate(usage_data):
        hour = t % 24
        is_peak = 9 <= hour <= 17
        expected = base_load * (peak_factor if is_peak else 1.0)
        ctx.observe(f"usage_{t}", aleator.normal(expected, noise), usage)
```

## Performance Characteristics

Aleator achieves high performance through architectural choices optimized for scalar probabilistic programming:

### Address System Optimization

- **Address Interning**: 6.9x MCMC speedup through address de-duplication (documented optimization)
- **Static Addresses**: Compile-time names avoid heap allocation
- **Hierarchical Addresses**: Nested structure without string concatenation
- **Integer Keys**: Hash operations on compact IDs instead of strings

### Distribution Sampling

- **Ziggurat Tables**: High-performance normal distribution sampling
- **Ratio-of-Uniforms**: Efficient beta distribution generation
- **Direct f64 Operations**: No tensor overhead, optimized for scalar math
- **Fastrand RNG**: High-quality pseudo-random number generation

### MCMC Implementation

- **MCMCContext**: Single-threaded optimization for MCMC loops
- **Address Caching**: Interning cost amortized across many evaluations
- **Memory Locality**: Compact data structures improve cache performance
- **Trace Replay**: Optimized for repeated model evaluation

Run benchmarks:

```bash
cd aleator && cargo bench  # Rust microbenchmarks
python examples/benchmark_mcmc.py  # Cross-language comparison
```

## Advanced Features

### Custom Initialization

```python
# Start from specific values (list of floats)
init = aleator.from_value([0.5, 1.0, -0.3])

# Start from prior distributions
init = aleator.from_prior()

# Add jitter to initial values
init = aleator.jittered(scale=0.1)

# Use in MCMC configuration
config = aleator.MCMCConfig(
    chains=4,
    samples=5000,
    init_method=init  # Custom initialization
)
```

### Trace Analysis

```python
# Forward sampling with trace inspection
ctx = aleator.Context()

# Build model manually
x = ctx.sample("x", aleator.normal(0.0, 1.0))
y = ctx.sample("y", aleator.normal(x, 0.5))
ctx.observe("obs", aleator.normal(y, 0.1), 1.5)

# Examine execution trace
trace = ctx.get_trace()
print(f"Total log probability: {trace.total_log_prob:.3f}")

# Inspect sample sites
for site in trace.sites():
    print(f"{site.address}: value={site.value:.3f}, "
          f"log_prob={site.log_prob:.3f}, observed={site.is_observed}")
```

### Result Analysis

```python
# Rich analysis of MCMC results
result = sampler.sample(model, config)

# Central tendency and spread
print(f"Mean: {result.mean():.3f}")
print(f"Std: {result.std():.3f}")

# Quantiles and credible intervals
quantiles = result.quantiles([0.025, 0.5, 0.975])
print(f"95% CI: [{quantiles[0]:.3f}, {quantiles[2]:.3f}]")

# Highest density interval
hdi_low, hdi_high = result.hdi(0.95)
print(f"95% HDI: [{hdi_low:.3f}, {hdi_high:.3f}]")

# Per-chain analysis
for i in range(result.num_chains):
    chain_samples = result.chain_samples(i)
    print(f"Chain {i}: {len(chain_samples)} samples")
```

## Development

Built with Rust and PyO3 for maximum performance. Uses uv for modern Python package management.

### Building from source

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Install uv (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Development build
uv run maturin develop

# Release build
uv run maturin develop --release
```

### Development workflow

```bash
# Format, lint, type-check, and test
uv run ruff format .           # Format code
uv run ruff check --fix .      # Lint with fixes
uv run mypy python/            # Type checking
uv run pytest tests/          # Run tests

# Run examples
uv run python examples/basic_usage.py
uv run python examples/benchmark_mcmc.py
```

### Performance testing

```bash
# Rust microbenchmarks
cd ../aleator && cargo bench

# Python cross-language benchmarks
uv run python examples/benchmark_mcmc.py
```

## Design Decisions

### Why Scalar-First?

Most real-world probabilistic models have scalar parameters. Tensor backends add complexity and overhead for the common case.

### Why No Automatic Differentiation?

HMC requires gradients, but Metropolis-Hastings is simpler and more robust. Aleator focuses on what works reliably in production.

### Why Address Interning?

MCMC repeatedly evaluates the same model. Address interning converts string operations to integer lookups, providing a 6.9x speedup.

### Why MCMC-Optimized Traces?

The execution trace stores only parameters (sampled values), not observations. This design choice provides significant performance benefits:

- **Memory Efficiency**: Avoids storing thousands of observations that never change during MCMC
- **Cache Locality**: Parameters are stored densely, improving CPU cache performance  
- **Zero Allocation**: MCMC iterations require no memory allocation for observations

Observations contribute to the total log probability but don't appear as sites in the trace. This asymmetric design reflects MCMC access patterns where parameters change millions of times but observations are fixed.

### Why Single-Threaded MCMC?

Python's GIL makes true parallelism difficult. Single-threaded optimization with parallel chains provides better performance characteristics.

### Why PyO3 over Pure Python?

Statistical sampling algorithms benefit significantly from compiled code. PyO3 provides near-native performance with Python ergonomics.

## License

Licensed under Apache 2.0 or MIT at your option.
