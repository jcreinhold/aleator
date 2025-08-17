# aleator-nuts

No-U-Turn Sampler (NUTS) implementation for efficient Hamiltonian Monte Carlo sampling.

## What This Crate Provides

NUTS is an advanced MCMC algorithm that automatically tunes trajectory length in Hamiltonian Monte Carlo. It provides:

- Automatic trajectory length determination (no manual tuning)
- Adaptive step size during warmup
- Mass matrix adaptation for optimal performance
- Divergence detection for numerical stability
- Parallel chain support with diagnostics

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-nuts = "0.1"
```

Basic usage with autodiff:

```rust
use aleator_nuts::{NutsSampler, NutsConfig};
use aleator_autodiff::{GradientContext, NUTSAutodiffAdapter};
use aleator_core::{Program, distributions::*};

// Define your model
#[derive(Clone)]
struct BayesianRegression {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Program<GradientContext> for BayesianRegression {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<()> {
        // Priors
        let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;
        let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // Likelihood
        for (i, (&x_i, &y_i)) in self.x.iter().zip(&self.y).enumerate() {
            let mu = intercept + slope * x_i;
            ctx.observe(format!("y_{}", i), &normal(mu, sigma), y_i)?;
        }

        Ok(())
    }
}

// Setup and run NUTS
let model = BayesianRegression { x: data_x, y: data_y };
let adapter = NUTSAutodiffAdapter::new(model, 3);  // 3 parameters

let config = NutsConfig::default()
    .with_target_accept_prob(0.8)
    .with_max_tree_depth(10);

let mut sampler = NutsSampler::new(config);
let results = sampler.sample(
    1000,     // warmup iterations
    2000,     // sampling iterations
    &adapter
)?;

// Analyze results
println!("Posterior means: {:?}", results.posterior_mean());
println!("R-hat: {:?}", results.r_hat());
```

## How NUTS Works

### Hamiltonian Monte Carlo Foundation

NUTS builds on HMC, which uses physics-inspired dynamics to explore probability distributions:

1. **Introduce momentum**: Add auxiliary momentum variables to create a joint system
2. **Simulate dynamics**: Use Hamiltonian equations to evolve the system
3. **Accept/reject**: Use Metropolis criterion to maintain detailed balance

The Hamiltonian is:

```
H(θ, p) = -log π(θ) + ½p^T M^(-1) p
```

Where θ are parameters, p is momentum, and M is the mass matrix.

### No-U-Turn Criterion

NUTS automatically determines when to stop trajectory simulation by detecting when the trajectory begins to turn back on itself:

```
(θ+ - θ-) · p+ < 0  OR  (θ+ - θ-) · p- < 0
```

This ensures efficient exploration without wasted computation.

### Tree Building Algorithm

NUTS builds a binary tree of states:

1. Start with initial state
2. Double tree size by extending forward or backward
3. Check U-turn criterion
4. Stop when U-turn detected or max depth reached
5. Sample final state from trajectory

## Configuration

### Basic Configuration

```rust
let config = NutsConfig::default()
    .with_target_accept_prob(0.8)   // Target Metropolis acceptance
    .with_max_tree_depth(10)         // Maximum doubling iterations
    .with_initial_step_size(0.1);    // Starting step size
```

### Advanced Options

```rust
let config = NutsConfig::default()
    .with_mass_matrix_adaptation(true)     // Adapt metric
    .with_step_size_adaptation(true)       // Adapt step size
    .with_max_energy_change(1000.0)        // Divergence threshold
    .with_seed(Some(42));                  // Reproducible sampling
```

## Adaptation During Warmup

NUTS adapts two key parameters during the warmup phase:

### Step Size Adaptation

Uses dual averaging to find optimal step size:

```rust
// Automatic during warmup
// Targets specified acceptance probability
// Uses Nesterov's dual averaging algorithm
```

### Mass Matrix Adaptation

Learns the covariance structure of the target:

```rust
// Estimates sample covariance
// Updates at specific windows
// Provides better exploration in correlated spaces
```

The default window schedule:

- Initial fast adaptation (75 iterations)
- Expanding windows with mass matrix updates
- Final fast adaptation period

## Working with Results

The `NutsResult` provides comprehensive diagnostics:

```rust
// Summary statistics
let means = results.posterior_mean();
let stds = results.posterior_std();

// Convergence diagnostics
let rhat = results.r_hat();          // Should be < 1.01
let ess = results.effective_sample_size();  // Higher is better

// Access samples
let samples = results.samples();      // Vec<ParameterVector>

// Check for problems
let divergences = results.num_divergences();
if divergences > 0 {
    println!("Warning: {} divergent transitions", divergences);
}

// Tree statistics
println!("Mean tree depth: {:.1}", results.mean_tree_depth());
println!("Mean accept prob: {:.3}", results.mean_accept_prob());
```

## Parallel Chains

Run multiple chains for better convergence assessment:

```rust
use aleator_nuts::{run_parallel_nuts, ParallelNutsConfig};

let config = ParallelNutsConfig {
    num_chains: 4,
    warmup_iterations: 1000,
    sampling_iterations: 2000,
    nuts_config: NutsConfig::default(),
};

let results = run_parallel_nuts(&adapter, config)?;

// Multi-chain diagnostics
println!("Split R-hat: {:?}", results.split_r_hat());
println!("Min ESS: {:.0}", results.min_ess());
```

## Diagnostics

### Divergences

Divergent transitions indicate numerical problems:

- **Few divergences** (<1%): Usually okay
- **Many divergences**: Reduce step size or reparameterize model
- **Systematic divergences**: May indicate model misspecification

### Effective Sample Size (ESS)

Measures the information content of samples:

- **ESS > 400**: Good for most purposes
- **ESS/iteration > 0.1**: Efficient sampling
- **Low ESS**: Increase iterations or improve adaptation

### R-hat Statistic

Measures convergence across chains:

- **R̂ < 1.01**: Good convergence
- **R̂ < 1.05**: Acceptable for exploration
- **R̂ > 1.1**: Poor convergence, run longer

### Energy Diagnostics

Monitor the energy distribution:

```rust
let ebfmi = results.energy_bayesian_fraction_missing_info();
if ebfmi < 0.3 {
    println!("Warning: Low E-BFMI suggests problematic geometry");
}
```

## Integration with Autodiff

NUTS requires gradients, provided through the `LogProbabilityModel` trait:

```rust
pub trait LogProbabilityModel: Send + Sync {
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> Result<(f64, ParameterVector)>;

    fn dimension(&self) -> usize;
}
```

The `NUTSAutodiffAdapter` provides this interface using JIT-compiled gradients for maximum performance.

## Performance Optimization

### Memory Management

- **Stack allocation**: For ≤32 parameters
- **Fixed tree size**: 32KB footprint regardless of trajectory
- **Thread-local buffers**: Reusable workspace
- **Zero allocations**: In hot sampling path

### Computational Efficiency

- **JIT-compiled gradients**: Via autodiff system
- **SIMD operations**: When available
- **Cache-friendly layout**: Bit-packed tree metadata
- **Parallel chains**: Linear scaling with cores

## Common Issues and Solutions

### High Number of Divergences

**Problem**: Many divergent transitions
**Solutions**:

- Decrease step size
- Increase target acceptance probability
- Reparameterize model (non-centered parameterization)
- Check for numerical overflow in log probability

### Hitting Maximum Tree Depth

**Problem**: Tree depth consistently at maximum
**Solutions**:

- Increase step size slightly
- Check for highly correlated parameters
- Consider reparameterization

### Low Effective Sample Size

**Problem**: ESS much lower than number of samples
**Solutions**:

- Run chains longer
- Improve mass matrix adaptation
- Check for multimodality
- Use multiple chains from dispersed starting points

### Slow Sampling

**Problem**: Low samples per second
**Solutions**:

- Profile gradient computation
- Simplify model if possible
- Use diagonal mass matrix for high dimensions
- Enable JIT compilation in autodiff

## Comparison with Other Samplers

| Feature              | NUTS    | Metropolis-Hastings    | HMC                           |
| -------------------- | ------- | ---------------------- | ----------------------------- |
| Tuning required      | Minimal | Step sizes             | Step size + trajectory length |
| Efficiency           | High    | Low for complex models | High                          |
| Robustness           | High    | Medium                 | Medium                        |
| Scales to high-dim   | Yes     | Poorly                 | Yes                           |
| Handles correlations | Well    | Poorly                 | Well                          |

## Theory References

The implementation follows:

- Hoffman & Gelman (2014) - Original NUTS algorithm
- Betancourt (2017) - Conceptual introduction to HMC
- Stan Reference Manual - Implementation details

## See Also

- [aleator-autodiff](../aleator-autodiff) - Gradient computation
- [aleator-diagnostics](../aleator-diagnostics) - Convergence diagnostics
- [Examples](examples/) - Complete examples
