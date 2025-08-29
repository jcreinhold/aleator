# Migration Guide: Context Objects to Callback Functions

This guide helps users migrate from the old context-passing API to the new callback-based API in aleator-py.

## Overview of Changes

The fundamental change is that models no longer receive context objects. Instead, they receive callback functions that perform sampling and observation operations.

### Why This Change?

1. **PyO3 Limitations**: Context objects cannot satisfy Send+Sync requirements for safe Python/Rust interop
2. **Performance**: Zero-copy operation through function closures
3. **Safety**: Eliminates complex ownership transfers and potential segfaults
4. **Simplicity**: Cleaner separation between Rust and Python responsibilities

## API Changes by Sampler

### MCMC (Metropolis-Hastings)

#### Old API (No Longer Works)

```python
def model(ctx):
    # Context object was passed
    mu = ctx.sample("mu", aleator.normal(0, 10))
    sigma = ctx.sample("sigma", aleator.gamma(2, 2))

    for i, obs in enumerate(data):
        ctx.observe(f"obs_{i}", aleator.normal(mu, sigma), obs)

    return mu

# Create sampler and run
sampler = aleator.MetropolisHastings(step_size=0.1)
result = sampler.sample(model, config)
```

#### New API (Current)

```python
def model(sample, observe):
    # Callback functions are passed
    mu = sample("mu", aleator.normal(0, 10))
    sigma = sample("sigma", aleator.gamma(2, 2))

    for i, obs in enumerate(data):
        observe(f"obs_{i}", aleator.normal(mu, sigma), obs)

    return mu

# Create sampler and run (same interface)
sampler = aleator.MetropolisHastings(step_size=0.1)
result = sampler.sample(model, config)
```

### Sequential Monte Carlo (SMC)

#### Old API (No Longer Works)

```python
def smc_model(ctx, observation, prev_state, index):
    if prev_state is None:
        state = ctx.sample("state", aleator.normal(0, 1))
    else:
        state = ctx.sample("state", aleator.normal(prev_state, 0.1))

    ctx.observe(f"obs_{index}", aleator.normal(state, 0.5), observation)
    return state
```

#### New API (Current)

```python
def smc_model(sample, observe, observation, prev_state, index):
    # Note: sample and observe are now first parameters
    if prev_state is None:
        state = sample("state", aleator.normal(0, 1))
    else:
        state = sample("state", aleator.normal(prev_state, 0.1))

    observe(f"obs_{index}", aleator.normal(state, 0.5), observation)
    return state
```

### NUTS (No-U-Turn Sampler)

**Important**: NUTS uses a different pattern because it requires gradient computation.

#### NUTS Still Uses Context Pattern

```python
from aleator.recording_context import RecordingContext
from aleator.lazy_distributions import Normal, Gamma

def nuts_model(ctx):
    # NUTS uses RecordingContext, not callback functions
    mu = ctx.sample("mu", Normal(0, 10))      # Note: Normal from lazy_distributions
    sigma = ctx.sample("sigma", Gamma(2, 2))  # Returns Symbolic objects

    ctx.observe("y", Normal(mu, sigma), data)
    return mu

# Build computational graph
recording_ctx = RecordingContext()
nuts_model(recording_ctx)

# Convert to lazy program
lazy_program = aleator.LazyProgram.from_json(recording_ctx.to_json())
nuts = aleator.NUTS.from_lazy_program(lazy_program)
results = nuts.sample(warmup=500, samples=1000)
```

## Common Migration Patterns

### Pattern 1: Simple Parameter Estimation

#### Before

```python
def estimate_mean(ctx):
    mu = ctx.sample("mu", aleator.normal(0, 10))
    for i, y in enumerate(data):
        ctx.observe(f"y_{i}", aleator.normal(mu, 1), y)
    return mu
```

#### After

```python
def estimate_mean(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    for i, y in enumerate(data):
        observe(f"y_{i}", aleator.normal(mu, 1), y)
    return mu
```

### Pattern 2: Hierarchical Models

#### Before

```python
def hierarchical(ctx):
    # Global parameters
    global_mu = ctx.sample("global_mu", aleator.normal(0, 10))
    global_sigma = ctx.sample("global_sigma", aleator.gamma(2, 2))

    # Group parameters
    group_mus = []
    for g in range(n_groups):
        with aleator.scope(ctx, f"group_{g}"):
            mu = ctx.sample("mu", aleator.normal(global_mu, global_sigma))
            group_mus.append(mu)

            # Observations
            for i, y in enumerate(group_data[g]):
                ctx.observe(f"y_{i}", aleator.normal(mu, 1), y)

    return {"global_mu": global_mu, "groups": group_mus}
```

#### After

```python
def hierarchical(sample, observe):
    # Global parameters
    global_mu = sample("global_mu", aleator.normal(0, 10))
    global_sigma = sample("global_sigma", aleator.gamma(2, 2))

    # Group parameters
    group_mus = []
    for g in range(n_groups):
        # Note: Hierarchical addressing still works
        mu = sample(f"group_{g}/mu", aleator.normal(global_mu, global_sigma))
        group_mus.append(mu)

        # Observations
        for i, y in enumerate(group_data[g]):
            observe(f"group_{g}/y_{i}", aleator.normal(mu, 1), y)

    return {"global_mu": global_mu, "groups": group_mus}
```

### Pattern 3: Time Series Models (SMC)

#### Before

```python
def kalman_filter(ctx, obs, prev_state, t):
    # State transition
    if prev_state is None:
        state = ctx.sample("x_0", aleator.normal(0, 1))
    else:
        state = ctx.sample(f"x_{t}", aleator.normal(prev_state, process_noise))

    # Observation model
    ctx.observe(f"y_{t}", aleator.normal(state, obs_noise), obs)

    return state
```

#### After

```python
def kalman_filter(sample, observe, obs, prev_state, t):
    # State transition
    if prev_state is None:
        state = sample("x_0", aleator.normal(0, 1))
    else:
        state = sample(f"x_{t}", aleator.normal(prev_state, process_noise))

    # Observation model
    observe(f"y_{t}", aleator.normal(state, obs_noise), obs)

    return state
```

## Direct Context Usage (Still Available)

If you need direct context control, you can still create and use contexts explicitly:

```python
# Create context directly
ctx = aleator.Context(seed=42)

# Use context methods
mu = ctx.sample("mu", aleator.normal(0, 10))
ctx.observe("y", aleator.normal(mu, 1), 2.5)

# Get trace
trace = ctx.get_trace()
log_prob = trace.total_log_prob
```

This is useful for:

- Debugging models
- Custom sampling algorithms
- Educational purposes

## Migration Checklist

When migrating your code:

- [ ] **Change model signatures**:
  - MCMC: `def model(ctx)` → `def model(sample, observe)`
  - SMC: `def model(ctx, obs, prev, t)` → `def model(sample, observe, obs, prev, t)`
  - NUTS: Keep as `def model(ctx)` but use `RecordingContext`

- [ ] **Update function calls**:
  - Replace `ctx.sample(...)` with `sample(...)`
  - Replace `ctx.observe(...)` with `observe(...)`

- [ ] **Handle NUTS differently**:
  - Import from `aleator.lazy_distributions` not `aleator`
  - Use `RecordingContext` not callback functions
  - Build lazy program before sampling

- [ ] **Update hierarchical models**:
  - Remove `with aleator.scope(ctx, ...)` blocks
  - Use hierarchical names directly: `sample("group_1/param", ...)`

- [ ] **Test thoroughly**:
  - Verify sampling still works
  - Check that results are similar
  - Ensure no performance regression

## Troubleshooting

### Error: "TypeError: model() takes 1 positional argument but 2 were given"

Your model still uses the old signature. Change:

```python
def model(ctx):  # Old
```

To:

```python
def model(sample, observe):  # New
```

### Error: "NameError: name 'ctx' is not defined"

You're using `ctx.sample()` or `ctx.observe()` with the new API. Use the callback functions directly:

```python
# Instead of: ctx.sample("mu", dist)
mu = sample("mu", dist)

# Instead of: ctx.observe("y", dist, value)
observe("y", dist, value)
```

### Error: "AttributeError: 'function' object has no attribute 'sample'"

You're trying to use callback functions like a context object. Remember they're functions:

```python
# Wrong: sample.sample("mu", dist)
# Right: sample("mu", dist)
```

### NUTS Not Working

NUTS requires a different approach:

1. Use `RecordingContext` not regular callbacks
2. Import distributions from `aleator.lazy_distributions`
3. Build a lazy program before creating the sampler

## Performance Considerations

The callback-based API provides:

- **Zero overhead**: No context object allocation
- **No copying**: Data stays in Rust
- **Better caching**: Improved memory locality
- **Same speed**: Benchmarks show no performance regression

## Getting Help

If you encounter issues during migration:

1. Check this migration guide
2. Review the [API Documentation](API.md)
3. Look at the [test examples](../tests/)
4. File an issue on GitHub with a minimal example

## Summary

The move to callback functions simplifies the API while solving fundamental technical challenges. Most code changes are mechanical replacements of `ctx.method()` with `callback()`. The main exception is NUTS, which continues to use a context-based pattern for gradient computation.

Key points:

- MCMC/SMC use callback functions
- NUTS uses RecordingContext (different pattern)
- Direct context usage still available when needed
- No performance impact from the change
