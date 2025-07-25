# Burn Backend Guide for Aleator Python Bindings

This guide explains how to use the Burn backend with automatic differentiation in Aleator's Python bindings.

## Overview

The Burn backend enables automatic differentiation for probabilistic programs, allowing gradient-based inference methods like Hamiltonian Monte Carlo (HMC). This is essential for efficient sampling in high-dimensional spaces and for computing gradients of log probabilities.

## Installation

To use the Burn backend, ensure aleator-py is built with the `burn-backend` feature:

```bash
cd aleator-py
maturin develop --features burn-backend
```

## Basic Usage

### 1. Creating a Burn Backend

```python
import aleator_py as aleator

# Try to create burn backend
try:
    backend = aleator.BurnBackend()
    print(backend)  # BurnBackend with automatic differentiation
except RuntimeError:
    print("Burn backend not available")
```

### 2. AutodiffScalar - Automatic Differentiation

The `AutodiffScalar` type enables gradient computation:

```python
# Create scalars that track gradients
x = aleator.AutodiffScalar(3.0, requires_grad=True)
y = aleator.AutodiffScalar(2.0, requires_grad=True)

# Perform operations
z = x * y  # z = 6.0

# Compute gradients
grads = aleator.backward(z, [("x", x), ("y", y)])
print(f"dz/dx = {grads.get('x')}")  # 2.0
print(f"dz/dy = {grads.get('y')}")  # 3.0
```

### 3. Generic Distributions

Use `normal_generic` and other generic distribution functions to create distributions that work with both backends:

```python
# With native backend (no gradients)
native_backend = aleator.NativeBackend()
native_dist = aleator.normal_generic(native_backend, mean=0.0, std=1.0)
native_sample = native_dist.sample()  # Returns float

# With burn backend (supports gradients)
burn_backend = aleator.BurnBackend()
burn_dist = aleator.normal_generic(burn_backend, mean=0.0, std=1.0)
burn_sample = burn_dist.sample()  # Returns AutodiffScalar
```

### 4. Generic Context

The `ContextGeneric` class works with either backend:

```python
# Create context with burn backend
ctx = aleator.ContextGeneric(burn_backend, seed=42)

# Create distribution
dist = aleator.normal_generic(burn_backend, 0.0, 1.0)

# Sample (returns AutodiffScalar)
x = ctx.sample("x", dist)

# Observe with float or AutodiffScalar
ctx.observe("y", dist, 1.5)  # Float observation
z = aleator.AutodiffScalar(2.0, requires_grad=True)
ctx.observe("z", dist, z)  # AutodiffScalar observation

# Get total log probability
log_prob = ctx.total_log_prob()
```

### 5. Hamiltonian Monte Carlo (HMC)

HMC uses gradients for efficient sampling:

```python
# Configure HMC
hmc_config = aleator.HMCConfig(
    step_size=0.1,
    num_leapfrog_steps=10,
    adapt_step_size=True,
    adapt_mass_matrix=True,
    target_accept_rate=0.65,
)

# Create sampler
hmc = aleator.HMC(hmc_config)


# Define model (currently uses internal test model)
def model(ctx):
    # Note: Python callbacks not yet fully supported
    pass


# Run sampling
mcmc_config = aleator.MCMCConfig(chains=4, samples=1000, warmup=500)
result = hmc.sample(model, mcmc_config)

# Analyze results
print(f"Mean: {result.mean()}")
print(f"R-hat: {result.diagnostics.r_hat}")
print(f"ESS: {result.diagnostics.ess}")
```

## Mathematical Operations

AutodiffScalar supports all standard mathematical operations:

```python
x = aleator.AutodiffScalar(2.0, requires_grad=True)

# Arithmetic
y = x + 1.0  # Addition
y = x - 1.0  # Subtraction
y = x * 2.0  # Multiplication
y = x / 2.0  # Division
y = -x  # Negation

# Mathematical functions
y = x.exp()  # Exponential
y = x.log()  # Natural logarithm
y = x.sqrt()  # Square root
y = x.pow(3.0)  # Power
y = x.sin()  # Sine
y = x.cos()  # Cosine
```

## Gradient Computation Examples

### Example 1: Log Probability Gradient

```python
# Create a distribution
dist = aleator.normal_generic(burn_backend, mean=0.0, std=1.0)

# Evaluate log probability at a point
x = aleator.AutodiffScalar(1.5, requires_grad=True)
log_prob = dist.log_prob(x)

# Compute gradient of log_prob w.r.t. x
grads = aleator.backward(log_prob, [("x", x)])
gradient = grads.get("x")  # For N(0,1): d(log_prob)/dx = -x = -1.5
```

### Example 2: Multi-Parameter Gradient

```python
# Multiple parameters
mu = aleator.AutodiffScalar(0.0, requires_grad=True)
sigma = aleator.AutodiffScalar(1.0, requires_grad=True)
x = aleator.AutodiffScalar(2.0, requires_grad=True)

# Compute function
# Note: Currently distributions don't support AutodiffScalar parameters
# This is a simplified example
y = (x - mu) / sigma
z = -0.5 * y * y  # Simplified log prob

# Compute all gradients
grads = aleator.backward(z, [("x", x), ("mu", mu), ("sigma", sigma)])
```

## Current Limitations

1. **Python Callbacks in HMC**: HMC currently uses a fixed internal model. Full Python callback support with burn backend is in development.

2. **Distribution Parameters**: Distributions currently don't accept AutodiffScalar parameters (only float). This limits some gradient computations.

3. **Backend Matching**: The system doesn't enforce strict backend matching between contexts and distributions, which may lead to gradient loss.

4. **Tensor Operations**: AutodiffScalar currently only supports scalar operations. Full tensor support is planned.

## Performance Considerations

- The burn backend adds overhead for gradient tracking
- Use native backend when gradients aren't needed
- HMC is most efficient for continuous, differentiable models
- Batch operations are not yet optimized

## Troubleshooting

### "Burn backend not available"

- Ensure aleator-py was built with `--features burn-backend`
- Try creating a BurnBackend() - if it raises RuntimeError, the backend is not available

### Gradient is None

- Ensure variables have `requires_grad=True`
- Check that operations maintain gradient flow
- Sampling operations break gradient flow

### HMC Acceptance Rate Issues

- High acceptance (>0.9): Increase step size
- Low acceptance (<0.5): Decrease step size
- Use adaptive step size during warmup

## Future Features

- Full Python callback support for HMC
- AutodiffScalar distribution parameters
- Tensor operations for batch computation
- NUTS (No-U-Turn Sampler)
- Variational inference with gradients
- GPU acceleration via Burn

## Example: Bayesian Linear Regression (Future)

Once Python callbacks are fully supported:

```python
def linear_regression_model(ctx, X, y):
    # Prior on coefficients
    beta = ctx.sample("beta", aleator.normal_generic(ctx.backend, 0.0, 10.0))
    sigma = ctx.sample("sigma", aleator.gamma_generic(ctx.backend, 1.0, 1.0))

    # Likelihood
    for i, (xi, yi) in enumerate(zip(X, y)):
        pred = beta * xi
        ctx.observe(f"y_{i}", aleator.normal_generic(ctx.backend, pred, sigma), yi)
```

This will enable efficient gradient-based inference for complex models.
