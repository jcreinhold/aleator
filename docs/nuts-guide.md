# NUTS (No-U-Turn Sampler) Guide

## Overview

The No-U-Turn Sampler (NUTS) is a state-of-the-art Markov Chain Monte Carlo (MCMC) algorithm that extends Hamiltonian Monte Carlo (HMC) by automatically determining the optimal trajectory length. This eliminates the need to manually tune one of HMC's most sensitive parameters.

## Key Features

- **Automatic trajectory length**: No need to specify the number of leapfrog steps
- **Adaptive step size**: Dual averaging during warmup for optimal step size
- **Mass matrix adaptation**: Learns parameter correlations for efficient sampling
- **Comprehensive diagnostics**: Advanced monitoring and quality warnings
- **High performance**: Optimized autodiff integration and memory pooling

## Quick Start

```rust
use aleator::nuts::{sample_nuts, NutsConfig};
use aleator::autodiff::{Variable, AutodiffResult};

// Define your model
fn my_model(vars: &[Variable]) -> AutodiffResult<Variable> {
    let mu = vars[0].clone();
    let sigma = vars[1].clone();

    // Prior: mu ~ N(0, 10)
    let mu_prior = Variable::constant(-0.5) * (mu.square()? / Variable::constant(100.0))?;

    // Prior: sigma ~ HalfNormal(0, 5)
    let sigma_prior = Variable::constant(-0.5) * (sigma.square()? / Variable::constant(25.0))?;

    // Likelihood: data ~ N(mu, sigma)
    let data = vec![1.2, 0.8, 1.5, 0.9];
    let mut likelihood = Variable::constant(0.0);
    for &y in &data {
        let residual = Variable::constant(y) - mu.clone();
        let log_prob = Variable::constant(-0.5) *
            ((residual.square()? / sigma.square()?)? +
             Variable::constant(2.0 * std::f64::consts::PI).ln()? +
             Variable::constant(2.0) * sigma.clone().ln()?)?;
        likelihood = (likelihood + log_prob)?;
    }

    Ok((mu_prior + sigma_prior + likelihood)?)
}

// Run NUTS sampling
let results = sample_nuts(
    my_model,
    2,                    // number of parameters
    &[0.0, 1.0],         // initial values
    1000,                // warmup iterations
    2000,                // sampling iterations
    None,                // use default config
)?;

// Check diagnostics
println!("{}", results.diagnostics.report());
```

## Configuration

NUTS can be configured through the `NutsConfig` struct:

```rust
use aleator::nuts::NutsConfig;

let config = NutsConfig {
    // Initial step size for leapfrog integration
    initial_step_size: 0.1,

    // Target acceptance probability (0.8 is optimal for NUTS)
    target_accept_prob: 0.8,

    // Maximum tree depth (prevents runaway trajectories)
    max_tree_depth: 10,

    // Use dense mass matrix for correlated parameters
    use_dense_mass_matrix: false,

    // Energy threshold for divergence detection
    energy_threshold: 1000.0,

    // Maximum warmup iterations
    max_warmup_iterations: 1000,
};
```

## Advanced Diagnostics

NUTS provides comprehensive diagnostics to assess sampling quality:

```rust
// Get basic diagnostics
let basic_diagnostics = &results.diagnostics;
println!("Mean acceptance rate: {:.3}", basic_diagnostics.mean_accept_stat);
println!("Divergent transitions: {}", basic_diagnostics.n_divergent);

// Get advanced diagnostics with warnings
let monitor = results.advanced_diagnostics();
println!("{}", monitor.report());

// Check for specific warnings
for warning in &monitor.warnings {
    match warning {
        QualityWarning::LowEBFMI { value, .. } => {
            println!("Warning: Low E-BFMI ({:.3}) indicates poor exploration", value);
        }
        QualityWarning::HighDivergenceRate { rate, .. } => {
            println!("Warning: High divergence rate ({:.3})", rate);
        }
        _ => {}
    }
}
```

## Progress Monitoring

For long-running chains, use progress callbacks:

```rust
use aleator::nuts::{NutsSampler, PrintProgressCallback};

// Create progress monitor
let mut progress = PrintProgressCallback::new(
    3000,  // total iterations
    1000,  // warmup iterations
    100,   // print every 100 iterations
);

// Use with custom sampler (advanced usage)
let mut sampler = NutsSampler::new(dimension, config)?;
// ... configure sampler with callback
```

## Best Practices

### 1. Model Parameterization

**Use transformed parameters for constrained variables:**

```rust
// For positive parameters, use log transform
let sigma = log_sigma.exp()?;

// For parameters in (0,1), use logit transform
let p = Variable::constant(1.0) / (Variable::constant(1.0) + (-logit_p).exp()?)?;
```

**Non-centered parameterization for hierarchical models:**

```rust
// Instead of: theta_j ~ N(mu, tau)
// Use: theta_j = mu + tau * eta_j where eta_j ~ N(0, 1)
let theta_j = mu.clone() + tau.clone() * eta_j;
```

### 2. Initialization

Start from reasonable initial values:

```rust
// Bad: random initialization far from typical set
let initial = vec![100.0, -50.0, 0.001];

// Good: near expected posterior
let initial = vec![0.0, 1.0, 0.0];
```

### 3. Warmup Configuration

- Use at least 500-1000 warmup iterations
- For complex models, increase to 2000-5000
- Monitor adaptation progress through step size history

### 4. Handling Divergences

If you see divergent transitions:

1. **Increase `target_accept_prob`** to 0.9 or 0.95
2. **Decrease `initial_step_size`**
3. **Check model parameterization** - use better transforms
4. **Increase `max_tree_depth`** if hitting the limit

### 5. Mass Matrix Selection

- **Diagonal** (default): Good for uncorrelated parameters
- **Dense**: Better for strongly correlated parameters
- Dense requires more warmup iterations but can be more efficient

## Common Issues and Solutions

### Issue: Low E-BFMI

**Symptom**: `E-BFMI < 0.2`

**Solution**:

- Reparameterize your model
- Check for label switching in mixture models
- Increase warmup iterations

### Issue: High R-hat Values

**Symptom**: `R-hat > 1.1` (requires multiple chains)

**Solution**:

- Run longer chains
- Check for multimodality
- Improve initialization

### Issue: Low Effective Sample Size

**Symptom**: `ESS < 100` per parameter

**Solution**:

- Run more iterations
- Use dense mass matrix for correlated parameters
- Consider thinning if autocorrelation is very high

### Issue: Hitting Max Tree Depth

**Symptom**: Many iterations at `max_tree_depth`

**Solution**:

- Increase `max_tree_depth` to 12-15
- This often indicates challenging posterior geometry
- Consider reparameterization

## Performance Tips

1. **Use appropriate data structures**: Pre-compute constants outside the model function
2. **Vectorize operations**: Process multiple data points together when possible
3. **Profile your model**: Most time is spent in gradient computation
4. **Memory efficiency**: Reuse `Variable` instances when possible

## Examples

See the `examples/` directory for complete examples:

- `nuts_tutorial.rs`: Basic Bayesian regression
- `nuts_hierarchical.rs`: Eight schools hierarchical model
- `nuts_model_comparison.rs`: Model comparison with WAIC

## Theory

NUTS builds a binary tree of states by:

1. Starting from current position
2. Randomly extending trajectory forward or backward
3. Doubling trajectory length each iteration
4. Stopping when a "U-turn" is detected

The U-turn criterion ensures the trajectory doesn't double back, which would indicate we've explored the full extent of the current energy level.

### Hamiltonian Dynamics

NUTS simulates Hamiltonian dynamics with:

- Position `q` (parameters)
- Momentum `p` (auxiliary variables)
- Hamiltonian `H(q,p) = U(q) + K(p)`
- Potential energy `U(q) = -log π(q)`
- Kinetic energy `K(p) = p^T M^(-1) p / 2`

### Adaptation

During warmup, NUTS adapts:

- **Step size** via dual averaging
- **Mass matrix** via Welford's algorithm
- Uses windowed adaptation for stability

## References

- Hoffman, M. D., & Gelman, A. (2014). The No-U-turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. JMLR.
- Betancourt, M. (2017). A Conceptual Introduction to Hamiltonian Monte Carlo.
- Stan Development Team. Stan Reference Manual.
