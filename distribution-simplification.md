# Distribution System Simplification Plan

## Executive Summary

This document outlines a comprehensive plan to radically simplify the distribution system in the Aleator codebase by:
1. Removing redundant distribution representations (individual structs, traits, CompactDistribution)
2. Eliminating the problematic Categorical distribution 
3. Using the Distribution enum as the single source of truth
4. Maintaining algorithm-specific proposal logic where it belongs

## Design Philosophy

Following the principles in `docs/contributing/code-standards.md`:
- **Simple over easy**: One Distribution enum is simpler than multiple representations
- **Avoid complecting**: Don't mix distribution representation with proposal mechanisms
- **Separation of concerns**: Keep MCMC proposals in aleator-mcmc, Hamiltonian proposals in aleator-nuts, etc.
- **Deep modules**: Simple Distribution enum interface hiding implementation details

## Current Architecture Problems

1. **Multiple representations**: Distribution trait, individual structs (Normal, Beta, etc.), Distribution enum, CompactDistribution
2. **Categorical distribution**: Fixed `[f64; 10]` array makes enum 96 bytes instead of 24
3. **Unnecessary indirection**: Factory functions return structs, contexts expect enum
4. **Mixed concerns**: CompactDistribution conflates memory optimization with MCMC proposals

## Target Architecture

- **Single Distribution enum** (24 bytes) used everywhere
- **No Categorical** (use DiscreteUniform or dedicated type if needed)
- **Algorithm-specific proposals**: Each inference method handles its own proposal logic
- **Direct storage**: No conversions or compact representations needed

## Implementation Phases

### Phase 1: Remove Categorical Distribution
**Goal**: Eliminate the problematic Categorical variant that bloats the enum to 96 bytes

1. **Remove Categorical variant** from `Distribution` enum in `distribution.rs`
2. **Delete** `crates/aleator-distributions/src/discrete/categorical.rs`
3. **Remove** categorical factory function from `factory.rs`
4. **Update** the single example using it (`hardware_aware_race_detection.rs`) to use DiscreteUniform(0, 2)
5. **Remove** Categorical exports from `discrete/mod.rs`

### Phase 2: Remove Individual Distribution Structs
**Goal**: Delete all redundant struct implementations

1. **Delete struct files** in `crates/aleator-distributions/src/`:
   - `continuous/`: normal.rs, beta.rs, gamma.rs, uniform.rs, student_t.rs, log_normal.rs, laplace.rs, cauchy.rs, half_cauchy.rs, chi_square.rs, f_distribution.rs, inverse_gamma.rs, logistic.rs, weibull.rs
   - `discrete/`: bernoulli.rs, binomial.rs, discrete_uniform.rs, geometric.rs, negative_binomial.rs
2. **Update** `continuous/mod.rs` and `discrete/mod.rs` to remove struct exports
3. **Delete** associated Params types (NormalParams, BetaParams, etc.)

### Phase 3: Remove Distribution Trait
**Goal**: Eliminate the trait-based abstraction layer

1. **Delete** Distribution trait definition from `traits.rs`
2. **Delete** DiscreteDistribution trait
3. **Remove** or update `traits.rs` exports in `lib.rs`
4. **Delete** `traits.rs` if it becomes empty

### Phase 4: Update Factory Functions
**Goal**: Factory functions return Distribution enum directly

Update all factory functions in `factory.rs`:
```rust
// Before
pub fn normal(mean: f64, std: f64) -> Normal {
    Normal::new(mean, std)
}

// After
pub fn normal(mean: f64, std: f64) -> Distribution {
    assert!(std > 0.0, "Normal std must be positive");
    Distribution::Normal { mean, std }
}
```

Functions to update: normal, beta, gamma, uniform, student_t, log_normal, laplace, cauchy, half_cauchy, chi_square, f_distribution, inverse_gamma, logistic, weibull, bernoulli, binomial, discrete_uniform, geometric, negative_binomial

### Phase 5: Create MCMC-Specific Proposal Module
**Goal**: Maintain MCMC proposal logic without polluting the Distribution enum

Create `crates/aleator-mcmc/src/proposals/mod.rs`:
```rust
//! MCMC-specific proposal generation for Metropolis-Hastings sampling.
//!
//! This module implements random-walk proposals with appropriate constraints
//! for each distribution type. These proposals are specific to MCMC and
//! should not be confused with other inference methods' proposal mechanisms.

use aleator_distributions::distribution::Distribution;
use fastrand::Rng;

/// Generate a Metropolis-Hastings random walk proposal.
///
/// Each distribution type has specific proposal strategies:
/// - Normal: Gaussian random walk
/// - Beta/Uniform: Logit-normal proposals with bounds
/// - Bernoulli: Flip with probability based on step size
/// - Discrete: Uniform selection over support
pub fn generate_mh_proposal(
    distribution: &Distribution,
    current: f64,
    step_size: f64,
    rng: &mut Rng,
) -> f64 {
    match distribution {
        Distribution::Normal { .. } => {
            // Gaussian random walk
            current + step_size * normal_01(rng)
        }
        Distribution::Beta { .. } | Distribution::Uniform { min, max } => {
            // Logit-normal for bounded distributions
            let (lower, upper) = match distribution {
                Distribution::Uniform { min, max } => (*min, *max),
                _ => (0.0, 1.0),
            };
            propose_bounded(current, step_size, lower, upper, rng)
        }
        Distribution::Bernoulli { p } => {
            // Flip with probability proportional to step size
            if rng.f64() < step_size { 1.0 - current } else { current }
        }
        // ... other distributions
    }
}

/// Compute log Jacobian adjustment for constrained parameters.
pub fn log_jacobian_adjustment(
    distribution: &Distribution,
    current: f64,
    proposed: f64,
) -> f64 {
    match distribution {
        Distribution::Beta { .. } => {
            // Log Jacobian for logit transform
            let logit_current = (current / (1.0 - current)).ln();
            let logit_proposed = (proposed / (1.0 - proposed)).ln();
            logit_current - logit_proposed
        }
        Distribution::Gamma { .. } => {
            // Log transform Jacobian
            proposed.ln() - current.ln()
        }
        _ => 0.0, // No adjustment for unconstrained
    }
}

/// Check if distribution has tractable discrete support for exact sampling.
pub fn is_discrete_tractable(distribution: &Distribution) -> bool {
    matches!(distribution, 
        Distribution::Bernoulli { .. } |
        Distribution::DiscreteUniform { min, max } if (max - min) <= 10
    )
}
```

### Phase 6: Remove CompactDistribution
**Goal**: Use Distribution enum directly in traces

1. **Delete** `crates/aleator-mcmc/src/distributions/compact.rs`
2. **Update** `SampleSite` in `parameters/types.rs`:
   ```rust
   pub struct SampleSite {
       pub address: Address,
       pub value: f64,
       pub log_prob: f64,
       pub distribution: Distribution,  // Direct enum storage
       pub is_observed: bool,
   }
   ```
3. **Update** all references to CompactDistribution in:
   - `parameters/trace.rs`
   - `sampling/context.rs`
   - `chains/single.rs`
4. **Replace** CompactDistribution method calls with:
   - `compact.type_name()` → `distribution.type_name()`
   - `compact.propose()` → `generate_mh_proposal(&distribution, ...)`
   - `compact.log_jacobian_adjustment()` → `log_jacobian_adjustment(&distribution, ...)`

### Phase 7: Fix Context Implementations
**Goal**: Update all contexts to work with the simplified system

1. **MCMCContext** (`aleator-mcmc/src/sampling/context.rs`):
   - Remove `distribution.kind()` calls
   - Use `distribution.type_id()` directly
   - Remove CompactDistribution conversions

2. **GradientContext** (`aleator-autodiff/src/api/context.rs`):
   - Remove generic type parameters from sample/observe
   - Change to use `&Distribution` directly:
   ```rust
   pub fn sample(&mut self, distribution: &Distribution) -> Result<TrackedValue, ContextError>
   pub fn observe(&mut self, distribution: &Distribution, value: f64) -> Result<(), ContextError>
   ```

3. **StandardContext** (`aleator-model/src/context/`):
   - Already uses Distribution enum, should work unchanged

### Phase 8: Clean Up Dependencies
**Goal**: Remove all obsolete imports and references

1. **Remove imports**:
   - `use aleator_distributions::{Normal, Beta, Gamma, ...}`
   - `use aleator_distributions::DistributionKind`
   - `use aleator_distributions::traits::Distribution as DistTrait`

2. **Update examples** to import only factory functions:
   ```rust
   use aleator_distributions::{normal, beta, uniform};  // Factory functions
   use aleator_distributions::Distribution;  // Only if needed directly
   ```

3. **Fix compilation errors** throughout the workspace

### Phase 9: Testing and Validation
**Goal**: Ensure the simplification maintains correctness and performance

1. **Run test suite**: `cargo test --workspace`
2. **Run benchmarks**: `cargo bench --package aleator-benchmarks`
3. **Test examples**: Verify all examples still work
4. **Memory verification**: Confirm Distribution enum is 24 bytes
5. **Performance check**: Ensure MCMC performance is maintained or improved

## Expected Outcomes

### Code Reduction
- Remove ~2000+ lines of redundant code
- Delete ~25 files (individual distribution implementations)
- Eliminate 3 layers of abstraction

### Performance Improvements
- **Memory**: 4x reduction when Categorical removed (96 → 24 bytes)
- **Cache**: Better locality with smaller structs
- **CPU**: Direct enum dispatch, no trait vtables or conversions

### Simplicity Gains
- Single Distribution enum as source of truth
- Factory functions return what contexts expect
- No conversion layers or compact representations
- Clear separation of concerns (distributions vs. proposals)

## Migration Guide for Users

### Before
```rust
use aleator_distributions::{Normal, Distribution};
let dist: Normal = normal(0.0, 1.0);
ctx.sample(&dist)?;
```

### After
```rust
use aleator_distributions::{normal, Distribution};
let dist: Distribution = normal(0.0, 1.0);  // Returns enum directly
ctx.sample(&dist)?;  // Identical usage!
```

Users' code remains nearly identical - the simplification is mostly internal.

## Risk Mitigation

1. **Version control**: Each phase is atomic and can be rolled back
2. **Test coverage**: Extensive test suite catches regressions
3. **Benchmarks**: Performance benchmarks ensure no degradation
4. **Gradual migration**: Each phase can be tested independently

## Success Criteria

- [ ] All tests pass
- [ ] Benchmarks show no performance regression
- [ ] Distribution enum is 24 bytes (not 96)
- [ ] No CompactDistribution or individual struct types remain
- [ ] Examples work unchanged
- [ ] Code is demonstrably simpler and more maintainable