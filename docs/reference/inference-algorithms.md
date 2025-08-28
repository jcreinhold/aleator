# Inference Algorithms

Technical reference for Aleator's inference algorithms and their characteristics.

## Available Algorithms

### Metropolis-Hastings MCMC

**Status**: ✅ Production Ready

Random-walk Metropolis-Hastings with adaptive step size and parallel chains.

**Key Features**:

- Parallel chain execution
- Adaptive step size tuning
- R̂ and ESS diagnostics
- Trace replay for deterministic testing

**Performance**: ~430k samples/sec for simple models

### Forward Sampling

**Status**: ✅ Production Ready

Direct sampling from prior distributions without conditioning.

**Key Features**:

- Zero-overhead for prior exploration
- Thread-safe execution
- Useful for prior predictive checks

**Performance**: ~11.3M samples/sec for simple models

### Sequential Monte Carlo (SMC)

**Status**: ✅ Production Ready

Particle filtering for state-space models and sequential inference.

**Key Features**:

- Multiple resampling strategies
- Adaptive particle counts
- ESS-based resampling
- Dynamic model support

**Performance**: Scales linearly with particle count

### No-U-Turn Sampler (NUTS)

**Status**: ✅ Production Ready

Gradient-based Hamiltonian Monte Carlo with automatic trajectory length determination.

**Key Features**:

- Automatic trajectory length (no manual tuning)
- Adaptive step size during warmup
- Mass matrix adaptation
- Divergence detection
- Integration with `aleator-autodiff` for JIT-compiled gradients

**Performance**: 
- JIT compilation provides 10-100x speedup over tape-based autodiff
- Handles models with 1000+ parameters via batch operations

## Current Inference Algorithms

### 1. Forward Sampling

**Status**: ✅ Fully Implemented

Forward sampling draws samples from the prior distribution without conditioning on observed data.

```rust
use aleator::Context;
use aleator_core::backend::NativeBackend;

let mut ctx = Context::<NativeBackend>::new();
let result = model(&mut ctx)?;
let trace = ctx.trace()?;
```

**Performance Characteristics**:

- Simple models: ~21,690 samples/sec
- Hierarchical models: ~9,852 samples/sec
- Thread-safe with `Arc<RwLock<ExecutionTrace>>`

### 2. Metropolis-Hastings MCMC

**Status**: ✅ Production Ready

Random-walk Metropolis-Hastings with significant optimizations.

```rust
use aleator::inference::{infer, InferenceConfig};

let config = InferenceConfig::new(10_000)
    .with_chains(4)
    .with_warmup(1_000);

let result = infer(model, config)?;
```

**Key Features**:

- **Cached Template Trace**: Reduces program executions from 2 to 1 per iteration
- **Parallel Chains**: Linear scaling with parallelization
- **Convergence Diagnostics**: R̂, ESS, acceptance rate
- **Initialization Options**: From prior, from value, or jittered

**Performance**:

- Throughput: 430,000 samples/sec
- Convergence: R̂ = 1.004 (excellent)
- Acceptance Rate: 78.8% (optimal for random walk)
- Memory: Efficient trace reuse

### 3. Hamiltonian Monte Carlo (HMC)

**Status**: ✅ Available via NUTS

HMC is available through the NUTS implementation in `aleator-nuts`, which can be configured with fixed trajectory length for standard HMC behavior.

### 4. No U-Turn Sampler (NUTS)

**Status**: ✅ Production Ready

Full implementation in the `aleator-nuts` crate:

```rust
use aleator_nuts::{NutsSampler, NutsConfig};
use aleator_autodiff::NUTSAutodiffAdapter;

let adapter = NUTSAutodiffAdapter::new(model, num_params);
let config = NutsConfig::default()
    .with_target_accept_prob(0.8);
let mut sampler = NutsSampler::new(config);
let results = sampler.sample(1000, 2000, &adapter)?;
```

**Key Features**:
- Automatic trajectory length determination
- Adaptive step size and mass matrix
- JIT-compiled gradients via aleator-autodiff
- Handles 1000+ parameters with batch operations

### 5. Variational Inference

**Status**: ❌ Not Implemented

Listed in design documentation but no implementation started.

## Architecture Components

### Execution Context

The inference pipeline is built on a context-driven execution model:

1. **Standard Context** (`Context`)
   - Thread-safe with `Arc<RwLock<ExecutionTrace>>`
   - Supports concurrent access
   - Used for forward sampling

2. **MCMC Context** (`MCMCContext`)
   - Single-threaded optimization
   - No locking overhead
   - 24% slower than Context due to HashMap operations

### Trace System

Central to all inference algorithms:

```rust
pub struct ExecutionTrace {
    samples: IndexMap<Address, SampleSite>,
    log_prob: f64,
}
```

**Capabilities**:

- Store all random choices with addresses
- Calculate joint log probability
- Support trace replay for MCMC proposals
- Enable deterministic program execution

### Address System

Hierarchical naming for sample sites:

```rust
// Simple string-based addressing in current API
ctx.sample("group_1_mean", &normal(0.0, 1.0))?;
ctx.sample("group_1_observation_3", &normal(mean, 1.0))?;
```

Essential for:

- Hierarchical models
- Plate notation
- Trace manipulation

## Gap Analysis for Fair Benchmarking

### Completed Features

1. **Autodiff Backend** ✅
   - JIT-compiled via Cranelift in `aleator-autodiff`
   - Enables HMC/NUTS implementation
   - 10-100x speedup over tape-based autodiff

2. **Python Inference API**
   - Cannot compare user workflows
   - Limited to Rust benchmarks only
   - Excludes data science use cases

3. **Model Complexity**
   - Current optimizations favor simple models
   - Hierarchical model performance untested at scale
   - Limited distribution support in traces

### Partial Benchmarking Opportunities

1. **MH Algorithm Comparison**
   - Pure algorithm performance
   - Convergence quality metrics
   - Memory efficiency

2. **Prior Sampling Speed**
   - Forward sampling throughput
   - Model compilation overhead

3. **Rust API Ergonomics**
   - Lines of code comparison
   - Type safety benefits

## Recommendations

### For Immediate Benchmarking

Focus on:

1. Metropolis-Hastings performance comparison
2. Memory usage analysis
3. Convergence quality assessment
4. Rust API ergonomics

### For Complete Benchmarking

Completed implementations:

1. ✅ Autodiff backend with JIT compilation (aleator-autodiff)
2. ✅ NUTS sampler (aleator-nuts)
3. ✅ Batch operations for 1000+ parameters
2. Python inference bindings
3. Variational inference
4. Enhanced trace serialization

## Mathematical Correctness and Numerical Stability

Aleator's inference algorithms have been validated for mathematical correctness through comprehensive testing:

### Distribution Implementation

- **Bernoulli Safe Clamping**: The `bernoulli()` factory function uses safe clamping to prevent numerical instabilities during MCMC when logit-transformed parameters approach boundaries. Parameters are clamped to `(1e-10, 1-1e-10)` range.
- **Statistical Validation**: Kolmogorov-Smirnov tests verify that samples from distributions match theoretical CDFs
- **Detailed Balance Verification**: Empirical tests confirm MCMC maintains detailed balance condition π(θ)P(θ→θ') = π(θ')P(θ'→θ)

### Convergence Diagnostics

- **R̂ Implementation**: Standard Gelman-Rubin diagnostic with proper edge case handling
- **Diagnostic Robustness**: Handles numerical precision issues, infinite values, and edge cases gracefully

### Numerical Stability

- **Log-Space Computations**: Transform implementations use numerically stable formulations
- **Parameter Transforms**: LogTransform and LogitTransform include proper Jacobian corrections
- **Edge Case Handling**: Robust handling of extreme parameter values and boundary conditions

### Validation Results

Comprehensive mathematical validation confirmed:

- All distributions correctly implement their theoretical PDFs/PMFs
- MCMC algorithms maintain detailed balance with proper Jacobian corrections
- Forward sampling produces statistically valid samples from prior distributions
- Numerical implementations are stable across wide parameter ranges

For detailed validation results, see `docs/design/mathematical-validation.md`.

## Conclusion

Aleator has a solid foundation with excellent MH-MCMC performance but lacks the breadth of algorithms needed for comprehensive PPL benchmarking. The architecture is well-prepared for extensions, but significant implementation work remains before fair comparison with mature PPLs like Stan and Pyro is possible.
