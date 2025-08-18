# aleator-mcmc

Metropolis-Hastings MCMC implementation with production-ready optimizations and convergence diagnostics.

## What This Crate Provides

A high-performance Random Scan Metropolis-Hastings sampler that:

- Handles continuous and discrete parameters
- Runs multiple chains in parallel
- Provides convergence diagnostics (R̂, ESS)
- Uses exact conditional sampling when beneficial
- Optimizes memory usage for large models

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-mcmc = "0.1"
```

Basic usage:

```rust
use aleator_mcmc::{MetropolisHastings, MHConfig};
use aleator_core::{Context, distributions::*};

// Define your model
fn model(ctx: &mut Context) -> Result<f64> {
    let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
    let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

    // Observe data
    ctx.observe("obs1", &normal(mu, sigma), 1.5)?;
    ctx.observe("obs2", &normal(mu, sigma), 2.0)?;

    Ok(mu)
}

// Configure and run
let config = MHConfig::default()
    .with_chains(4)
    .with_warmup(1000)
    .with_samples(5000);

let sampler = MetropolisHastings::new(model, config)?;
let result = sampler.run()?;

// Analyze results
println!("Posterior mean: {:.3}", result.mean());
println!("R-hat: {:.3}", result.rhat());
println!("ESS: {:.0}", result.ess());
```

## Algorithm Details

### Random Scan Metropolis-Hastings

The sampler uses a random scan approach:

1. **Select** a parameter uniformly at random
2. **Propose** a new value from a proposal distribution
3. **Evaluate** the acceptance ratio
4. **Accept/Reject** based on the ratio

This approach works well for models with many parameters and avoids the need for careful tuning of a joint proposal.

### Acceptance Ratio

The Metropolis-Hastings acceptance ratio is:

```
α = min(1, [p(θ'|x) / p(θ|x)] × [q(θ|θ') / q(θ'|θ)])
```

Where:

- `p(θ|x)` is the posterior probability
- `q(θ'|θ)` is the proposal distribution
- For symmetric proposals, the q ratio cancels out

## Key Optimizations

### Separate Worlds Design

MCMC has asymmetric access patterns:

- **Parameters**: Few, accessed millions of times
- **Observations**: Many, accessed once per setup

We store only parameters in the trace, computing observation contributions once. This reduces memory from O(params + observations) to O(params).

### Exact Conditional Sampling

For discrete parameters with small support (like Bernoulli), we compute the exact conditional distribution:

```rust
// For a binary parameter, evaluate both possibilities
let log_prob_0 = evaluate_model_with(param = 0);
let log_prob_1 = evaluate_model_with(param = 1);

// Sample from exact conditional (100% acceptance)
let prob_1 = exp(log_prob_1 - log_max) / normalizer;
```

This eliminates rejections for discrete parameters.

### Delta-Based Updates

Instead of cloning the entire trace for proposals:

1. Record the original value (O(1))
2. Modify in place
3. Evaluate the model
4. Keep or rollback based on acceptance

This eliminates the ~1.4μs clone overhead per proposal.

## Configuration

### Basic Configuration

```rust
let config = MHConfig::default()
    .with_chains(4)           // Number of parallel chains
    .with_warmup(1000)        // Warmup iterations per chain
    .with_samples(5000)       // Post-warmup samples per chain
    .with_step_size(0.1)      // Global step size
    .with_seed(Some(42));     // Reproducible sampling
```

### Advanced Options

```rust
let config = MHConfig::default()
    .with_parallel(true)                    // Use parallel chains
    .with_num_threads(8)                    // Thread pool size
    .with_thin(10)                          // Keep every 10th sample
    .with_initial_position(initial_params)  // Start from specific values
    .with_verbose(true);                     // Progress reporting
```

### Per-Parameter Step Sizes

```rust
use std::collections::HashMap;

let mut step_sizes = HashMap::new();
step_sizes.insert("mu".to_string(), 0.5);
step_sizes.insert("sigma".to_string(), 0.1);

let config = MHConfig::default()
    .with_parameter_step_sizes(step_sizes);
```

## Convergence Diagnostics

The sampler provides comprehensive diagnostics following current best practices:

### R-hat (Potential Scale Reduction)

```rust
let rhat = result.rhat();  // Should be < 1.01 for convergence

// Per-parameter R-hat
for param in result.parameter_names() {
    println!("{}: R̂ = {:.3}", param, result.rhat_for(param));
}
```

### Effective Sample Size (ESS)

```rust
let bulk_ess = result.bulk_ess();   // ESS for central estimates
let tail_ess = result.tail_ess();   // ESS for tail quantiles

// Should have ESS > 400 for reliable estimates
if bulk_ess < 400.0 {
    println!("Warning: Low ESS, run more iterations");
}
```

### Acceptance Rate Monitoring

```rust
let stats = result.statistics();
println!("Mean acceptance rate: {:.1%}", stats.mean_acceptance_rate);

// Per-parameter rates
for (param, rate) in &stats.parameter_acceptance_rates {
    println!("{}: {:.1%}", param, rate);
}
```

## Proposal Distributions

The sampler automatically selects appropriate proposals:

| Distribution | Proposal Type  | Target Accept Rate |
| ------------ | -------------- | ------------------ |
| Normal       | Gaussian walk  | 23.4%              |
| Beta         | Logit-normal   | 44%                |
| Gamma        | Log-normal     | 23.4%              |
| Uniform      | Reflected walk | 44%                |
| Bernoulli    | Flip           | 100% (exact)       |
| Categorical  | Uniform        | Varies             |

## Step Size Adaptation

During warmup, step sizes adapt to achieve target acceptance rates:

```rust
// Adaptive warmup (recommended)
let config = MHConfig::default()
    .with_warmup(1000)        // Adapts during these iterations
    .with_step_size(0.1);     // Initial guess

// The sampler will adjust step sizes every 50 iterations
// to achieve optimal acceptance rates for each parameter type
```

## Memory Efficiency

The implementation uses several techniques to minimize memory usage:

- **CompactDistribution**: 24-byte representation of any distribution
- **Parameter-only traces**: Don't store observations
- **In-place updates**: Avoid cloning during proposals
- **Arena allocation**: For temporary computations

## Parallel Execution

Run multiple chains in parallel for better exploration:

```rust
let config = MHConfig::default()
    .with_chains(8)          // 8 parallel chains
    .with_parallel(true)     // Enable parallelism
    .with_num_threads(8);    // Thread pool size

let result = sampler.run()?;

// Results automatically merged across chains
println!("Total samples: {}", result.num_samples());
```

## Working with Results

The `MCMCResult` provides rich analysis capabilities:

```rust
// Summary statistics
println!("Mean: {:.3}", result.mean());
println!("Median: {:.3}", result.median());
println!("95% CI: [{:.3}, {:.3}]", result.quantile(0.025), result.quantile(0.975));

// Access raw samples
let samples = result.samples();  // Vec<ParameterVector>

// Export for analysis
result.write_csv("samples.csv")?;
result.write_json("samples.json")?;

// Trace plots (if plotting enabled)
result.plot_traces("traces.png")?;
```

## Performance Characteristics

Typical performance on modern hardware:

- Simple models: 1-5M samples/second
- Medium models (10 params): 100K-500K samples/second
- Large models (100 params): 10K-50K samples/second

The exact performance depends on:

- Model complexity (likelihood evaluations)
- Number of observations
- Parameter types (discrete vs continuous)
- Step size tuning

## Mathematical Foundation

### Metropolis-Hastings Algorithm

The implementation correctly satisfies the detailed balance condition:

```
π(θ) × P(θ → θ') = π(θ') × P(θ' → θ)
```

where π is the target distribution and P is the transition kernel.

### Acceptance Probability

For proposals with Jacobian adjustment (e.g., Beta, Gamma):

```rust
let log_jacobian = compute_jacobian(current, proposed);
let log_ratio = proposed_log_prob - current_log_prob + log_jacobian;
let accept_prob = log_ratio.min(0.0).exp();
```

This ensures correct sampling from constrained distributions.

### Mathematical Verification

The implementation has been verified against analytical posteriors:

- **Normal-Normal**: Converges to N(μₙ, σₙ²) within Monte Carlo error
- **Beta-Bernoulli**: Matches Beta(α+s, β+f) exactly
- **Gamma-Poisson**: Recovers Gamma(α+Σx, β+n) posterior

See [MATHEMATICAL_VERIFICATION.md](docs/MATHEMATICAL_VERIFICATION.md) for complete proofs.

## Theory and References

The implementation follows established theory:

- Roberts & Rosenthal (2001) - Optimal scaling (target 23.4% acceptance)
- Vehtari et al. (2021) - Rank-normalized R̂ diagnostics
- Tierney (1994) - Markov chain theory and ergodicity
- Chib & Greenberg (1995) - Understanding Metropolis-Hastings

## See Also

- [aleator-diagnostics](../aleator-diagnostics) - Convergence diagnostics
- [aleator-nuts](../aleator-nuts) - No-U-Turn Sampler
- [Examples](examples/) - Complete examples
