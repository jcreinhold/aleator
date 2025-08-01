# Metropolis-Hastings Implementation TODO

## Critical Issues

### 1. **Incorrect Acceptance Rate Target** (algorithm.rs:115-120)

The code targets 0.234 acceptance rate for all parameters:

```rust
// Target 0.234 for optimal Random Walk Metropolis
if rate < 0.234 {
    self.step_size *= 0.95;
} else if rate > 0.234 {
    self.step_size *= 1.05;
}
```

**Problem**: The optimal acceptance rate of 0.234 applies only to Gaussian targets in high dimensions (Roberts & Rosenthal, 2001). For other distributions:

- Bounded distributions (Beta, Uniform): Optimal rate ≈ 0.44
- Heavy-tailed distributions: Different optimal rates
- Low dimensions: Higher optimal rates

**Fix**: Implement distribution-specific target rates based on theoretical results.

### 2. **Simplified R̂ Calculation** (diagnostics.rs:294-306)

The ESS calculation uses a crude approximation:

```rust
// Simple ESS approximation: ESS ≈ N / R-hat
let ess = total_samples as f64 / r_hat;
```

**Problem**: This ignores autocorrelation within chains, potentially overestimating ESS by orders of magnitude.

**Fix**: Implement proper autocorrelation-based ESS as done in `convergence.rs`.

### 3. **InitMethod Uses i32 Instead of f64** (config.rs:121-128)

```rust
pub enum InitMethod {
    Fixed(i32), // Should be f64
    Dispersed {
        center: i32, // Should be f64
        scale: i32,  // Should be f64
    },
}
```

**Problem**: Prevents initialization with non-integer values, limiting practical use.

**Fix**: Change all i32 to f64 for proper continuous parameter support.

## Mathematical Correctness Issues

### 4. **Missing Jacobian Adjustment for Transformed Proposals** (exact_conditional.rs:276-301)

The Beta and Gamma proposal implementations use transformed spaces (logit, log) but don't adjust the acceptance ratio for the Jacobian:

```rust
// Logit-normal random walk: logit(θ') ~ N(logit(θ), σ²)
let logit_proposed = normal(logit_current, step_size).sample(rng);
```

**Problem**: The acceptance ratio should include the Jacobian determinant:

- Beta: |dlogit/dθ| = 1/(θ(1-θ))
- Gamma: |dlog/dθ| = 1/θ

**Fix**: Adjust acceptance probability computation in algorithm.rs to account for proposal asymmetry.

### 5. **Uniform Reflection Implementation** (exact_conditional.rs:303-324)

The reflected Gaussian walk for Uniform uses modular arithmetic which can create bias at boundaries.

**Problem**: The reflection implementation using `rem_euclid` doesn't preserve detailed balance exactly due to numerical precision at fold points.

**Fix**: Implement proper boundary reflection or use truncated normal proposals.

## Performance Inefficiencies

### 6. **Redundant Parameter Lookup** (algorithm.rs:323-337)

```rust
let param_idx = uniform(0.0, parameters.len() as f64).sample(&mut rng) as usize;
let param = parameters.get_mut(param_idx)...;
// Later...
let current_site = current_trace.get(&param.address)...;
let compact_dist = current_trace.get_compact_distribution(&param.address)...;
```

**Problem**: Multiple lookups of the same parameter in the trace (3 separate hash lookups).

**Fix**: Add a method to get all parameter info in one lookup, or cache the site reference.

### 7. **Unnecessary String Formatting in Hot Path** (context.rs:534-544)

```rust
let combined = format!("{result_str}/{component_str}");
result = combined.into_address();
```

**Problem**: String allocation in address construction during every sample/observe call.

**Fix**: Use a pre-allocated buffer or implement hierarchical addresses more efficiently.

### 8. **Suboptimal Step Size Adaptation** (algorithm.rs:109-124)

Current adaptation uses fixed multipliers (0.95/1.05) which converge slowly.

**Problem**: Takes many iterations to find optimal step size, wasting warmup samples.

**Fix**: Implement Robbins-Monro stochastic approximation or dual averaging (Hoffman & Gelman, 2014).

## Missing Features

### 9. **No Thinning Implementation** (algorithm.rs)

The config supports `thin` parameter but it's never used in the sampling loop.

**Problem**: Users expect thinning to work but samples aren't actually thinned.

**Fix**: Implement thinning in the sampling loop.

### 10. **InitMethod Not Implemented** (algorithm.rs)

The `InitMethod` enum exists but is never used - all chains start from the prior.

**Problem**: No way to initialize chains dispersed or from specific values.

**Fix**: Implement initialization logic in `initialize_all_parameters`.

### 11. **No Adaptation Schedule** (algorithm.rs:459-471)

Step size adaptation happens every 50 iterations during warmup with no schedule.

**Problem**: Continues adapting throughout warmup, preventing convergence assessment.

**Fix**: Implement adaptation windows (e.g., stop adapting in last 50% of warmup).

## Memory Inefficiencies

### 12. **Observation Count Without Storage** (trace.rs:175-180)

```rust
self.observed_count += 1;
```

**Problem**: Tracks count of observations but provides no way to retrieve observation info, making the count misleading.

**Fix**: Either store observation metadata or remove the count entirely.

### 13. **Pre-allocation Hints Ignored for Large Models** (context.rs:144-159)

The capacity hint only pre-allocates the Vec but not the HashMap index.

**Problem**: For models with >32 parameters, HashMap reallocation still occurs.

**Fix**: Pre-allocate the HashMap when capacity > INLINE_PARAM_CAPACITY.

## API Design Issues

### 14. **Inconsistent Static vs Dynamic Addresses** (result.rs)

Three ways to access parameters with 25x performance difference:

- `get_samples_static("theta")` - fast
- `get_samples_by_address(&addr)` - fast
- `get_samples("theta")` - slow

**Problem**: Easy to accidentally use the slow path.

**Fix**: Make the fast path more discoverable or remove the slow path.

### 15. **observed_sites() Returns Empty Vec** (trace.rs:360-362)

```rust
pub const fn observed_sites(&self) -> Vec<SampleSite> {
    Vec::new() // Observations not stored in this implementation
}
```

**Problem**: Silently returns empty vector instead of indicating observations aren't available.

**Fix**: Return `Option<Vec<SampleSite>>` or document this clearly in the API.

## Documentation Issues

### 16. **Misleading Discrete Support Documentation** (exact_conditional.rs:354-357)

Claims exact conditional sampling is "more efficient than proposal-based updates" but doesn't mention the K model evaluations cost.

**Problem**: Users might enable this for large categorical distributions.

**Fix**: Document the O(K) cost and recommend only for K ≤ 10.

### 17. **Thread Safety Documentation** (context.rs:654-660)

The `unsafe impl Send/Sync` has comments but lacks formal safety proof.

**Problem**: Future maintainers might not understand the invariants.

**Fix**: Add detailed SAFETY comments with all invariants that must be maintained.

## Algorithmic Improvements

### 18. **No Variance Estimation for Parameters** (algorithm.rs)

The algorithm doesn't estimate parameter variances during warmup, missing an opportunity for better proposals.

**Fix**: Track running variance estimates to inform proposal covariance.

### 19. **No Support for Block Updates** (algorithm.rs)

Only updates one parameter at a time, limiting efficiency for correlated parameters.

**Fix**: Add support for updating correlated parameter blocks together.

### 20. **Missing Rao-Blackwellization** (algorithm.rs)

For models with conjugate components, we could marginalize some parameters analytically.

**Fix**: Add framework for identifying and exploiting conjugacy.

## Numerical Stability

### 21. **Potential Overflow in Categorical Support** (exact_conditional.rs:386)

```rust
let k = self.param1 as usize;
```

**Problem**: No bounds checking - large/negative param1 could cause issues.

**Fix**: Add validation in the constructor.

### 22. **Log Probability Accumulation Error** (trace.rs:459-461)

```rust
pub fn update_total_log_prob_delta(&mut self, delta: f64) {
    self.total_log_prob += delta;
}
```

**Problem**: Floating-point errors accumulate over millions of updates.

**Fix**: Implement Kahan summation or periodic recomputation.

## Testing Gaps

### 23. **No Tests for Multimodal Distributions**

The convergence diagnostics include folded R̂ for multimodality but no tests verify this works.

### 24. **No Tests for Adaptive Step Sizes**

Step size adaptation is critical but untested.

### 25. **No Integration Tests with Real Models**

Only unit tests exist - need end-to-end tests with hierarchical models.

## Priority Fixes

1. **High**: Fix InitMethod types (#3), implement thinning (#9), fix Jacobian adjustments (#4)
2. **Medium**: Improve step size adaptation (#8), implement proper ESS (#2), fix acceptance rate targets (#1)
3. **Low**: API improvements (#14, #15), documentation fixes (#16, #17), performance optimizations (#6, #7)

These issues should be addressed systematically, with critical correctness issues taking precedence over performance optimizations.
