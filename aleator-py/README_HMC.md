# HMC Python Bindings

This document explains the current state of HMC (Hamiltonian Monte Carlo) support in the Python bindings.

## Current Status

The HMC Python bindings are partially implemented:

✅ **Completed:**

- `HMCConfig` class with all configuration parameters
- `HMC` sampler class with conditional compilation
- Feature detection with `is_hmc_available()`
- Graceful error messages when burn-backend is not available
- Python tests for HMC functionality

⚠️ **Current Limitation:**

- The HMC sampler currently uses a fixed test program (standard normal) instead of accepting Python callbacks
- This is because HMC requires a burn backend Context, which needs different Python wrapping than the NativeBackend
- As a result, all HMC samples will be from a standard normal distribution regardless of the model passed
- This demonstrates that the infrastructure works but the Python-to-Rust callback mechanism needs to be implemented

## Usage (when fully implemented)

```python
import aleator_py as aleator

# Check if HMC is available
if aleator.is_hmc_available():
    # Create HMC sampler
    config = aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=10, adapt_step_size=True)
    hmc = aleator.HMC(config)

    # Define model
    def model(ctx):
        x = ctx.sample("x", aleator.normal(ctx.backend(), 0.0, 1.0))
        return x

    # Run sampling
    mcmc_config = aleator.MCMCConfig(chains=4, samples=1000)
    result = hmc.sample(model, mcmc_config)
else:
    print("HMC requires burn-backend feature")
```

## Building with HMC Support

To build with HMC support:

```bash
cd aleator-py
maturin develop --features burn-backend
```

## Future Work

To complete the HMC Python bindings, we need to:

1. Create a `PyBurnContext` wrapper that wraps `Context<BurnBackend>`
2. Implement a Python-callable Program trait implementation that:
   - Accepts a Python function
   - Creates the appropriate context wrapper
   - Handles the callback correctly
3. Update the distributions to work with burn backend tensors when needed

The main challenge is that HMC uses automatic differentiation, which requires a different backend (`BurnBackend`) than the standard `NativeBackend` used by Metropolis-Hastings. This means we need separate context wrappers and distribution implementations for the burn backend.
