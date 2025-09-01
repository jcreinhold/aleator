# aleator-mcmc

Random Scan Metropolis-Hastings MCMC implementation with automatic tuning and convergence diagnostics.

## What This Crate Provides

A high-performance Random Scan Metropolis-Hastings sampler that:

- Handles continuous and discrete parameters with scalar operations
- Runs multiple chains in parallel with convergence diagnostics  
- Uses component-wise parameter updates (memory efficient, O(n))
- Provides automatic step size adaptation during warmup
- Integrates with aleator-diagnostics for R̂ and ESS calculations

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-mcmc = "0.1"
```

Basic usage:

```rust
use aleator_mcmc::{mcmc, MCMCConfig, MCMCContext};
use aleator_distributions::{normal, beta, bernoulli};
use aleator_model::{Context, ContextError};

// Define your model
let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
    let p = ctx.sample(&beta(1.0, 1.0))?;
    ctx.observe(&bernoulli(p), 1.0)?;
    Ok(())
};

// Run with default configuration
let result = mcmc(model, MCMCConfig::default())?;

// Or customize configuration
let config = MCMCConfig::new()
    .with_chains(4)
    .with_samples(10_000)
    .with_warmup(1_000)
    .with_step_size(0.1);

let result = mcmc(model, config)?;

// Access results by parameter position
let posterior_samples = result.parameter_at(0).unwrap();
let mean: f64 = posterior_samples.iter().sum::<f64>() / posterior_samples.len() as f64;
println!("Posterior mean: {:.3}", mean);

// Check convergence
if result.converged() {
    println!("Chains converged (R̂ < 1.01)");
}
```

## Algorithm Details

### Random Scan Metropolis-Hastings

The sampler uses a component-wise random scan approach:

1. **Select** a parameter uniformly at random from all parameters
2. **Propose** a new value using parameter-specific proposal distribution
3. **Evaluate** the Metropolis-Hastings acceptance ratio
4. **Accept/Reject** the proposal and update the parameter

This approach is memory efficient (O(n) per iteration) and works well for models with many parameters, especially when parameters have different scales or types.

### Acceptance Ratio

The Metropolis-Hastings acceptance ratio includes Jacobian adjustments for constrained parameters:

```
α = min(1, [p(θ'|x) / p(θ|x)] × [q(θ|θ') / q(θ'|θ)] × |J|)
```

Where:
- `p(θ|x)` is the posterior log probability  
- `q(θ'|θ)` is the proposal distribution
- `|J|` is the Jacobian of the parameter transformation

## Key API Components

### Primary Entry Point

```rust
use aleator_mcmc::{mcmc, MCMCConfig, MCMCContext};

/// Run MCMC inference on a probabilistic model
pub fn mcmc<F>(model: F, config: MCMCConfig) -> Result<MCMCResult, MCMCError>
where
    F: Fn(&mut MCMCContext) -> Result<(), ContextError> + Send + Sync;
```

### Configuration

```rust
#[derive(Debug, Clone)]
pub struct MCMCConfig {
    pub chains: usize,                    // Number of parallel chains (default: 4)
    pub warmup: usize,                    // Warmup iterations per chain (default: 1000) 
    pub samples: usize,                   // Post-warmup samples per chain (default: 1000)
    pub thin: usize,                      // Thinning factor (default: 1)
    pub seed: Option<u64>,                // Random seed for reproducibility
    pub compute_diagnostics: bool,        // Enable convergence diagnostics (default: true)
    pub init_method: InitMethod,          // Chain initialization method
    pub step_size: Option<f64>,           // Base step size (default: 1.0 if None)
}

impl MCMCConfig {
    pub fn new() -> Self;
    pub fn with_chains(self, chains: usize) -> Self;
    pub fn with_samples(self, samples: usize) -> Self;
    pub fn with_warmup(self, warmup: usize) -> Self;
    pub fn with_step_size(self, step_size: f64) -> Self;
    pub fn with_seed(self, seed: Option<u64>) -> Self;
    // ... other builder methods
}
```

### Results

```rust
#[derive(Debug, Clone)]
pub struct MCMCResult {
    // Internal fields omitted
}

impl MCMCResult {
    /// Get samples for a parameter by position (0-indexed)
    pub fn parameter_at(&self, index: usize) -> Option<&[f64]>;
    
    /// Number of parameters in the model
    pub fn num_parameters(&self) -> usize;
    
    /// Check if chains have converged (R̂ < 1.01)
    pub fn converged(&self) -> bool;
    
    /// Overall convergence diagnostics
    pub fn diagnostics(&self) -> &ChainDiagnostics;
}
```

### Context for Model Definition

```rust
pub struct MCMCContext {
    // Internal implementation using aleator-address system
}

impl Context for MCMCContext {
    /// Sample from a distribution (automatically gets unique address)
    fn sample(&mut self, dist: &impl Distribution) -> Result<f64, ContextError>;
    
    /// Observe a value from a distribution  
    fn observe(&mut self, dist: &impl Distribution, value: f64) -> Result<(), ContextError>;
    
    /// Get the current log probability of the trace
    fn log_prob(&self) -> f64;
}
```

## Performance Characteristics

The implementation is optimized for:

- **Simple models**: 1-5M samples/second
- **Medium models** (10 parameters): 100K-500K samples/second  
- **Large models** (100+ parameters): 10K-50K samples/second

Performance depends on:
- Model complexity (likelihood evaluations per parameter)
- Number of observations vs parameters
- Step size tuning and acceptance rates

## Internal Optimizations

### Context-Owned Addressing

Uses aleator-address for deterministic parameter tracking:
- Each context owns an address counter
- Enables parallel execution without global state
- Supports trace replay for proposal evaluation

### In-Place Trace Updates

Proposal evaluation uses in-place trace modification:
1. Record original parameter value and log probability  
2. Update parameter in trace directly
3. Re-execute model to get new log probability
4. Accept/reject and rollback if needed

This avoids copying the entire trace for each proposal.

### Separate Worlds Design

Only parameters are stored in traces, not observations:
- Observations computed once during model setup
- Parameters updated millions of times during sampling
- Reduces memory from O(parameters + observations) to O(parameters)

## Configuration Examples

### Basic Usage

```rust
// Default configuration (4 chains, 1000 warmup, 1000 samples)
let result = mcmc(model, MCMCConfig::default())?;
```

### High-Quality Sampling

```rust  
let config = MCMCConfig::new()
    .with_chains(8)              // More chains for better mixing
    .with_samples(50_000)        // More samples for precision
    .with_warmup(10_000)         // Longer warmup for adaptation
    .with_step_size(0.1);        // Conservative step size

let result = mcmc(model, config)?;
```

### Reproducible Results

```rust
let config = MCMCConfig::new()
    .with_seed(Some(42))         // Fixed seed
    .with_chains(1);             // Single chain for determinism

let result = mcmc(model, config)?;
```

## Convergence Diagnostics

The sampler provides convergence diagnostics via aleator-diagnostics:

```rust
let result = mcmc(model, config)?;

// Overall convergence check
if result.converged() {
    println!("All parameters converged (R̂ < 1.01)");
} else {
    println!("Warning: Chains may not have converged");
}

// Detailed diagnostics
let diag = result.diagnostics();
println!("R̂: {:.4}", diag.r_hat);
println!("Bulk ESS: {:.0}", diag.bulk_ess); 
println!("Tail ESS: {:.0}", diag.tail_ess);
```

## Advanced Usage

### MetropolisHastings Sampler (Lower Level)

For more control, use the sampler directly:

```rust
use aleator_mcmc::{MetropolisHastings, MCMCSampler};

let sampler = MetropolisHastings::new(0.1)?;  // Step size
let result = sampler.sample(model, config)?;
```

### Custom Step Sizes

The sampler adapts step sizes during warmup, but you can provide initial values:

```rust
let config = MCMCConfig::new()
    .with_step_size(0.01)        // Conservative for challenging posteriors
    .with_warmup(2000);          // More warmup for adaptation
```

## Mathematical Foundation

### Detailed Balance

The implementation satisfies the detailed balance condition:

```
π(θ) × P(θ → θ') = π(θ') × P(θ' → θ)
```

This ensures convergence to the correct posterior distribution π(θ).

### Parameter Transformations

For constrained parameters (Beta, Gamma), proposals are made in transformed space with Jacobian adjustments:

- **Beta parameters**: Logit transformation
- **Gamma parameters**: Log transformation  
- **Uniform parameters**: Reflection at boundaries

## Theory and References

The implementation follows established MCMC theory:

- **Tierney (1994)**: Markov chain theory and ergodicity
- **Chib & Greenberg (1995)**: Understanding Metropolis-Hastings
- **Robert & Casella (2004)**: Monte Carlo Statistical Methods  
- **Vehtari et al. (2021)**: Rank-normalized R̂ diagnostics

## See Also

- [aleator-diagnostics](../aleator-diagnostics) - Convergence diagnostics (R̂, ESS)
- [aleator-address](../aleator-address) - Internal addressing system  
- [aleator-nuts](../aleator-nuts) - No-U-Turn Sampler for gradient-based sampling
- [aleator-model](../aleator-model) - Context trait and core model types