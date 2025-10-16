# Aleator-MCMC Deep Modules Refactoring

## Overview

This document outlines the refactoring of `aleator-mcmc` to implement a deep modules architecture with domain-driven organization. The goal is to create a minimal, powerful API that hides implementation complexity while making code location obvious.

## Problem Statement

The current `aleator-mcmc` crate suffers from:

1. **Poor discoverability**: Generic names like `engine/` and `algorithm/` don't reveal purpose
2. **API surface bloat**: 25+ public types when users need only 5
3. **Scattered functionality**: Related code spread across unrelated modules
4. **Shallow modules**: Complex interfaces that provide minimal value

## Solution: Domain-Driven Deep Modules

### Architecture Principles

- **Deep modules**: Simple interfaces hiding powerful functionality
- **Domain organization**: Code grouped by mathematical/algorithmic purpose
- **Minimal API**: Expose only what users need
- **Information hiding**: Implementation details stay private

### New Directory Structure

```
aleator-mcmc/src/
├── api/                    # Public interface (5 types only)
│   ├── config.rs          # MCMCConfig - configuration
│   ├── error.rs           # InferenceError - errors
│   ├── result.rs          # MCMCResult - results with methods
│   └── mod.rs             # Re-exports
│
├── sampling/              # Core MCMC mechanics
│   ├── metropolis.rs      # MetropolisHastings sampler
│   ├── proposal.rs        # Proposal distributions
│   ├── acceptance.rs      # Acceptance logic
│   └── context.rs         # MCMCContext
│
├── chains/                # Multi-chain execution
│   ├── single.rs          # Single chain logic
│   ├── parallel.rs        # Parallel chains
│   └── convergence.rs     # Convergence diagnostics
│
├── adaptation/            # Adaptive algorithms
│   ├── ram.rs            # Robust Adaptive Metropolis
│   ├── covariance.rs     # Covariance adaptation
│   ├── step_size.rs      # Step size tuning
│   └── warmup.rs         # Warmup strategies
│
├── parameters/            # Parameter management
│   ├── storage.rs        # ParameterStore
│   ├── trace.rs          # ExecutionTrace
│   ├── types.rs          # Internal types
│   └── transforms.rs     # Parameter transforms
│
└── distributions/         # Distribution utilities
    ├── compact.rs        # CompactDistribution
    └── transforms.rs     # Distribution transforms
```

## Public API Design

### Before: 25+ Types
```rust
pub use MetropolisHastings, MCMCConfig, InitMethod, InferenceError,
        InferenceResult, MCMCResult, ParameterMetadata, ParameterSamples,
        MCMCSampler, MCMCContext, AdaptiveMode, RAMConfig, RAMConfigBuilder,
        RobustAdaptiveMetropolis, AutoTuningConfig, ParameterStore,
        ExecutionTrace, ProposalDelta, SampleSite, ScalarState, ...;
```

### After: 5 Types
```rust
// Public types only:
pub struct MetropolisHastings { /* .. */ }  // The sampler
pub struct MCMCConfig { /* private fields */ }  // Configuration
pub struct MCMCResult<T> { /* private fields */ }  // Results
pub struct InferenceError { /* opaque */ }  // Errors  
pub trait MCMCSampler { /* .. */ }  // For extensibility
```

### Usage Example
```rust
use aleator_mcmc::prelude::*;

// Clear, explicit API
let sampler = MetropolisHastings::new(1.0)?;
let config = MCMCConfig::new()
    .with_chains(4)
    .with_samples(10_000)
    .with_adaptive();  // Hides RAM complexity

let result = sampler.sample(model, config)?;

// Access through methods, not fields
if result.has_converged() {
    println!("Mean: {:.3}", result.samples().mean());
    println!("R-hat: {:.3}", result.r_hat());
}
```

## Implementation Status

### Completed
- [x] Created domain-driven directory structure
- [x] Moved files to appropriate domains
- [x] Consolidated related functionality
- [x] Updated module imports and paths
- [x] Simplified public API exports (5 types)
- [x] Added accessor methods to MCMCResult
- [x] Updated lib.rs with new structure
- [x] Ran test suite - all 26 tests pass

### Remaining
- [ ] Update dependent crates (aleator, aleator-py)
- [ ] Clean up old empty directories

## Benefits

1. **Discoverability**: Domain names make location obvious
2. **Simplicity**: 80% reduction in public API surface
3. **Maintainability**: Clear boundaries between domains
4. **Consistency**: Aligns with `aleator-nuts` and `aleator-smc` structure

## Migration Guide

For users upgrading from the old API:

| Old Code | New Code |
|----------|----------|
| `InitMethod::FromPrior` | `config.init_from_prior()` |
| `AdaptiveMode::RAM(config)` | `config.with_adaptive()` |
| `result.diagnostics.r_hat` | `result.r_hat()` |
| `result.parameter_samples.samples` | `result.samples()` |

## Design Rationale

### Why MetropolisHastings stays public
Unlike a generic `sample()` function, `MetropolisHastings` clearly identifies the algorithm being used. This is important in a workspace with NUTS and SMC samplers.

### Why hide InitMethod enum
Users don't need to understand enum variants. Builder methods like `init_from_prior()` are clearer and allow future extension without breaking changes.

### Why accessor methods over public fields
Methods allow us to compute values lazily, validate access, and change internal representation without breaking the API.

## Testing Strategy

1. Ensure all existing tests pass
2. Verify examples compile with new API
3. Check benchmarks still run
4. Test that dependent crates (`aleator`, `aleator-py`) still build

## Conclusion

This refactoring transforms `aleator-mcmc` from a complex, scattered codebase into a clean, domain-driven architecture with a minimal public API. Users get full functionality through 5 simple types instead of 25+ complex ones.