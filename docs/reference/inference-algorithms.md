# Aleator Inference Pipeline

This document provides a comprehensive overview of Aleator's inference implementation, current capabilities, and readiness for comparative benchmarking.

## Executive Summary

Aleator currently provides:

- **Production-ready**: Metropolis-Hastings MCMC with excellent performance (430k samples/sec)
- **Functional**: Forward sampling from prior distributions
- **Missing**: HMC/NUTS (awaiting autodiff), variational inference, Python inference bindings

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
- **Parallel Chains**: Linear scaling with Rayon parallelization
- **Convergence Diagnostics**: R̂, ESS, acceptance rate
- **Initialization Options**: From prior, from value, or jittered

**Performance**:

- Throughput: 430,000 samples/sec
- Convergence: R̂ = 1.004 (excellent)
- Acceptance Rate: 78.8% (optimal for random walk)
- Memory: Efficient trace reuse

### 3. Hamiltonian Monte Carlo (HMC)

**Status**: ❌ Not Implemented

Placeholder exists at `aleator/src/inference/mcmc/hmc.rs`:

```rust
pub struct HamiltonianMonteCarlo;
// Awaiting autodiff implementation via Burn backend
```

### 4. No U-Turn Sampler (NUTS)

**Status**: ❌ Not Implemented

Placeholder exists at `aleator/src/inference/mcmc/nuts.rs`:

```rust
pub struct NoUTurnSampler;
// Awaiting autodiff implementation via Burn backend
```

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

## Python Bindings Status

**Current State**: ⚠️ Minimal

`aleator-py` only exposes distribution sampling:

```python
from aleator import Normal, Beta

# Direct sampling only
normal = Normal(0.0, 1.0)
sample = normal.sample()
```

**Missing**:

- Model execution
- MCMC sampling
- Forward sampling
- Diagnostics
- Trace manipulation

## Benchmarking Readiness Assessment

### ✅ Ready for Benchmarking

1. **Metropolis-Hastings vs Stan/Pyro MH**
   - Direct algorithm comparison possible
   - Performance metrics available
   - Convergence diagnostics implemented

2. **Forward Sampling vs Pyro**
   - Simple prior sampling comparison
   - Throughput benchmarks feasible

### ❌ Not Ready for Benchmarking

1. **HMC/NUTS Comparison**
   - Stan's primary strength
   - Aleator lacks implementation

2. **Variational Inference**
   - Pyro's core capability
   - No Aleator equivalent

3. **Python API Comparison**
   - Cannot benchmark user experience
   - No inference exposed to Python

## Performance Optimization Details

### Cached Template Trace

Metropolis-Hastings optimization that:

1. Executes model once to create template
2. Reuses trace structure for proposals
3. Reduces overhead by 50%

### Parallel Chain Execution

```rust
chains.par_iter_mut()
    .zip(rngs.par_iter_mut())
    .map(|(chain, rng)| {
        // Independent chain execution
    })
```

Linear scaling with number of chains.

## Gap Analysis for Fair Benchmarking

### Critical Gaps

1. **Autodiff Backend**
   - Blocks HMC/NUTS implementation
   - Limits to discrete/conjugate models
   - Reduces competitiveness vs Stan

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

Required implementations:

1. Autodiff backend (enables HMC/NUTS)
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
- **ESS Simplification**: Current ESS calculation uses simplified approximation `ESS ≈ N/R̂` rather than full autocorrelation-based calculation. This provides reasonable estimates when chains are well-mixed but may overestimate ESS for poorly mixing chains.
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
