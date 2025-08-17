# aleator-diagnostics

MCMC convergence diagnostics following current best practices from the statistical literature.

## What This Crate Does

Provides algorithm-agnostic convergence diagnostics for Markov Chain Monte Carlo (MCMC) samplers. Any MCMC implementation can use these functions to assess whether chains have converged and mixed well.

The diagnostics implement methods from:

- Vehtari et al. (2021) for rank-normalized R̂ and bulk/tail ESS
- Gelman & Rubin (1992) for the classic R̂ statistic

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-diagnostics = "0.1"
```

Analyze MCMC chains:

```rust
use aleator_diagnostics::{compute_split_rhat, compute_bulk_tail_ess};

// Your MCMC chains: Vec<Vec<f64>> where each inner vec is one chain
let chains = vec![
    vec![1.0, 1.1, 0.9, 1.2, ...],  // Chain 1
    vec![0.8, 1.0, 1.1, 0.95, ...], // Chain 2
    vec![1.05, 0.9, 1.15, 1.0, ...], // Chain 3
    vec![0.95, 1.2, 0.85, 1.1, ...], // Chain 4
];

let warmup = 1000;  // Number of warmup samples to exclude

// Check convergence with R̂
let rhat = compute_split_rhat(&chains, warmup);
println!("R̂ = {:.3}", rhat);
if rhat < 1.01 {
    println!("Chains have converged!");
}

// Check mixing with ESS
let (bulk_ess, tail_ess) = compute_bulk_tail_ess(&chains, warmup);
println!("Bulk ESS: {:.0}, Tail ESS: {:.0}", bulk_ess, tail_ess);
```

## Core Functions

### R̂ (R-hat) Statistics

Measure whether multiple chains have converged to the same distribution:

```rust
// Basic R̂ (Gelman-Rubin 1992)
let rhat = compute_basic_rhat(&chains, warmup);

// Split R̂ (splits each chain in half for more robust diagnosis)
let split_rhat = compute_split_rhat(&chains, warmup);

// Rank-normalized R̂ (Vehtari et al. 2021)
let rank_rhat = compute_rank_normalized_rhat(&chains, warmup);
```

**Interpretation:**

- R̂ < 1.01: Good convergence
- R̂ < 1.05: Acceptable for preliminary analysis
- R̂ > 1.1: Poor convergence, run chains longer

### Effective Sample Size (ESS)

Measure how many independent samples you have after accounting for autocorrelation:

```rust
// Basic ESS
let ess = compute_basic_ess(&chains, warmup);

// Bulk and tail ESS (more informative)
let (bulk_ess, tail_ess) = compute_bulk_tail_ess(&chains, warmup);
```

**Interpretation:**

- ESS > 400: Generally sufficient for central estimates
- Bulk ESS: Effectiveness for mean/median estimates
- Tail ESS: Effectiveness for extreme quantile estimates

### Comprehensive Diagnostics

Analyze all parameters at once:

```rust
use aleator_diagnostics::{compute_all_diagnostics, ChainDiagnostics};
use aleator_linalg::ParameterVector;

// Multi-parameter chains
let chain_samples: Vec<Vec<ParameterVector>> = /* your samples */;

let diagnostics = compute_all_diagnostics(&chain_samples, warmup);

println!("Max R̂ across parameters: {:.3}", diagnostics.max_rhat);
println!("Min bulk ESS: {:.0}", diagnostics.min_bulk_ess);
println!("Min tail ESS: {:.0}", diagnostics.min_tail_ess);

// Per-parameter details
for param in &diagnostics.parameter_diagnostics {
    println!("Parameter {}: R̂={:.3}, ESS={:.0}",
             param.parameter_index, param.split_rhat, param.bulk_ess);
}
```

## Autocorrelation Analysis

Understand the correlation structure in your chains:

```rust
use aleator_diagnostics::compute_autocorrelation;

let chain = vec![1.0, 1.1, 0.9, 1.2, ...];
let max_lag = 100;

let autocorr = compute_autocorrelation(&chain, max_lag);

// Find first negative autocorrelation (useful for ESS)
let first_negative = autocorr.iter()
    .position(|&ac| ac < 0.0)
    .unwrap_or(autocorr.len());
```

## Integration with MCMC Samplers

These diagnostics work with any MCMC sampler that produces chains of samples:

```rust
// Example with a generic MCMC result
struct MCMCResult {
    chains: Vec<Vec<f64>>,
    warmup: usize,
}

impl MCMCResult {
    fn diagnose(&self) -> bool {
        let rhat = compute_split_rhat(&self.chains, self.warmup);
        let (bulk_ess, tail_ess) = compute_bulk_tail_ess(&self.chains, self.warmup);

        // Convergence criteria
        rhat < 1.01 && bulk_ess > 400.0 && tail_ess > 400.0
    }
}
```

## Why These Diagnostics Matter

### Split R̂ vs Basic R̂

The split version detects non-stationarity within chains by treating each half as a separate chain. This catches problems that basic R̂ might miss.

### Bulk vs Tail ESS

Different parts of the distribution have different mixing rates:

- **Bulk ESS**: How well the center of the distribution is explored
- **Tail ESS**: How well the extremes are explored

Tail ESS is often lower and may be the limiting factor for accurate uncertainty quantification.

### Rank Normalization

Rank-based methods are more robust to outliers and heavy tails, providing reliable diagnostics even for challenging distributions.

## Algorithm Details

The implementations follow the Stan reference:

- Autocorrelation uses FFT for efficiency on long chains
- ESS computation uses the initial monotone sequence estimator
- R̂ uses the between/within chain variance method

All functions handle edge cases gracefully:

- Empty chains return sensible defaults
- Single chains return appropriate warnings via R̂ = 1.0
- Numerical issues are trapped and handled

## Performance

The diagnostics are designed for efficiency:

- FFT-based autocorrelation for O(n log n) complexity
- Parallel computation friendly (analyze chains independently)
- Memory efficient with streaming calculations where possible

## See Also

- [aleator-mcmc](../aleator-mcmc) - Metropolis-Hastings sampler using these diagnostics
- [aleator-nuts](../aleator-nuts) - NUTS sampler with built-in diagnostics
- [Stan Reference Manual](https://mc-stan.org/docs/reference-manual/analysis.html) - Detailed diagnostic explanations
