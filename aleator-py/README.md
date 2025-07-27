# Aleator Python Bindings

Fast, simple probabilistic programming for Python. Direct access to Rust's performance with a Pythonic API.

## Why Aleator?

Real engineering problems need probabilistic reasoning:

- "Should I retry this failed request?"
- "Is this metric anomalous?"
- "What's the optimal cache size?"

These aren't tensor problems. They're scalar problems. Aleator gives you blazing-fast probabilistic programming without the complexity.

## Installation

```bash
pip install aleator
```

## Quick Start

```python
import aleator


# Simple A/B test analysis
def ab_test_model(ctx, data):
    # Priors
    rate_a = ctx.sample("rate_a", aleator.beta(1.0, 1.0))
    rate_b = ctx.sample("rate_b", aleator.beta(1.0, 1.0))

    # Observe the data
    for click in data["clicks_a"]:
        ctx.observe(
            f"click_a_{click['id']}", aleator.bernoulli(rate_a), click["converted"]
        )

    for click in data["clicks_b"]:
        ctx.observe(
            f"click_b_{click['id']}", aleator.bernoulli(rate_b), click["converted"]
        )


# Run inference
data = {
    "clicks_a": [
        {"id": i, "converted": float(i % 10 < 3)} for i in range(100)
    ],  # 30% conversion
    "clicks_b": [
        {"id": i, "converted": float(i % 10 < 4)} for i in range(100)
    ],  # 40% conversion
}

sampler = aleator.MetropolisHastings(ab_test_model, samples=10_000)
result = sampler.run(data)

# Check if B is better
prob_b_better = np.mean(result.samples["rate_b"] > result.samples["rate_a"])
print(f"Probability B is better: {prob_b_better:.1%}")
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

Clean, intuitive model building:

```python
def my_model(ctx):
    # Sample from priors
    temperature = ctx.sample("temp", aleator.normal(20, 2))

    # Observe data
    ctx.observe("sensor_1", aleator.normal(temperature, 0.1), 19.8)
    ctx.observe("sensor_2", aleator.normal(temperature, 0.1), 20.1)
```

### MCMC Inference

Production-ready with parallel chains:

```python
# Configure sampler
sampler = aleator.MetropolisHastings(
    model_fn=my_model,
    samples=10_000,
    warmup=1_000,
    chains=4,  # Parallel chains
)

# Run inference
result = sampler.run()

# Automatic diagnostics
print(f"R-hat: {result.diagnostics.rhat}")  # Should be < 1.01
print(f"ESS: {result.diagnostics.ess}")  # Effective sample size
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

## Performance

Aleator is fast because it's simple:

- **Direct f64 operations** - No tensor overhead
- **Optimized algorithms** - Ziggurat for normal, Marsaglia-Tsang for gamma
- **Parallel chains** - Automatic parallelization
- **Zero-copy integration** - NumPy arrays without copying

Benchmark on your system:

```bash
python -m pytest benchmarks/ -v
```

## Advanced Features

### Custom Initialization

```python
# Start from specific values
init = aleator.from_value({"param1": 0.5, "param2": 1.0})

# Or with jitter
init = aleator.jittered(scale=0.1)

sampler = aleator.MetropolisHastings(model, init=init)
```

### Trace Analysis

```python
# Get full execution trace
ctx = aleator.Context()
model(ctx)
trace = ctx.trace()

# Analyze random choices
for site in trace.sites:
    print(f"{site.name}: {site.value} (log_p={site.log_prob})")
```

### Progress Monitoring

```python
sampler = aleator.MetropolisHastings(
    model,
    samples=100_000,
    progress=True,  # Show progress bar
)
```

## Development

Built with Rust and PyO3 for maximum performance.

### Building from source

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Build with maturin
pip install maturin
maturin develop --release
```

### Running tests

```bash
pytest tests/
mypy aleator/
```

## License

Licensed under Apache 2.0 or MIT at your option.
