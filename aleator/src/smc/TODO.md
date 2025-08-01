# Sequential Monte Carlo Implementation TODO

## Critical Issues

### 1. **Incorrect Marginal Likelihood Calculation** (algorithm.rs:161-172)

The marginal likelihood calculation incorrectly subtracts log(N) at initialization:

```rust
if t == 0 {
    let n_particles_f64 = n_particles as f64;
    let ml_increment = log_increment - n_particles_f64.ln();
    log_marginal_likelihood += ml_increment;
}
```

**Problem**: The initial weights should already include the 1/N factor implicitly. The correct formula is:

- At t=0: log p(y₁) = log(1/N Σᵢ p(y₁|x₁ⁱ))
- At t>0: log p(y*t|y*{1:t-1}) = log(Σᵢ wᵢ\_{t-1} p(y_t|xᵢ_t))

**Fix**: Remove the special case for t=0. The normalization handles the 1/N factor automatically.

### 2. **Weight Initialization Error** (algorithm.rs:258-265, 300-303)

Particles are initialized with log_weight = observation likelihood:

```rust
let obs_log_lik = ctx.observation_log_likelihood();
particles.push(Particle {
    trace: ctx.clone_trace(),
    log_weight: obs_log_lik,
    value,
});
```

**Problem**: Initial weights should be uniform (log(1/N)) for bootstrap particle filter. The observation likelihood should be incorporated during normalization for marginal likelihood calculation.

**Fix**: Initialize all particles with log_weight = 0.0 (uniform before normalization).

### 3. **Missing Importance Weight Correction** (algorithm.rs)

The implementation assumes bootstrap particle filter (proposal = prior) but doesn't explicitly handle other proposal distributions.

**Problem**: For optimal SMC, we need:

```
w_t ∝ w_{t-1} × p(y_t|x_t) × p(x_t|x_{t-1}) / q(x_t|x_{t-1}, y_t)
```

**Fix**: Add proposal distribution support or document bootstrap-only limitation.

## Mathematical Correctness Issues

### 4. **Resampling Weight Reset** (algorithm.rs:460)

After resampling, weights are set to 0.0:

```rust
new_particles.push(Particle {
    trace: p.trace,
    log_weight: 0.0, // Reset to equal (log) weights
    value: p.value,
});
```

**Problem**: Log of uniform weights 1/N is -log(N), not 0.0. While this works if weights are always normalized, it's mathematically incorrect.

**Fix**: Set to `-n_particles_f64.ln()` for mathematical correctness.

### 5. **ESS Calculation Efficiency** (weights.rs:99-113)

ESS converts log weights to weights unnecessarily:

```rust
let sum_sq: f64 = log_weights
    .iter()
    .map(|&lw| {
        let w = lw.exp();
        w * w
    })
    .sum();
```

**Problem**: Can compute ESS directly in log space to avoid exp() calls:

```
log(ESS) = -log(Σᵢ exp(2 × log wᵢ))
```

**Fix**: Implement log-space ESS calculation using log-sum-exp of doubled log weights.

### 6. **Numerical Instability in Weight Normalization** (weights.rs:59)

Uniform weight assignment for degenerate case:

```rust
let uniform = -(n as f64).ln();
log_weights.fill(uniform);
```

**Problem**: Should use proper casting and handle potential precision loss.

**Fix**: Use `f64::from(n).ln()` or handle large N explicitly.

## Performance Inefficiencies

### 7. **Redundant Cloning in Resampling** (algorithm.rs:448-468)

The resampling creates new ParticleSet instead of reordering:

```rust
let mut new_particles = ParticleSet::with_capacity(particles.capacity());
for &idx in indices {
    if let Some(p) = particles.get(idx) {
        new_particles.push(Particle {
            trace: p.trace,
            log_weight: 0.0,
            value: p.value,
        });
    }
}
*particles = new_particles;
```

**Problem**: Allocates new memory and clones all particles unnecessarily.

**Fix**: Implement in-place resampling using index permutation.

### 8. **Missing Trace Pooling** (algorithm.rs)

Each particle clones traces during resampling, creating many duplicate traces.

**Problem**: After resampling, many particles share the same ancestor trace but store independent copies.

**Fix**: Implement trace pooling or copy-on-write to share common prefixes.

### 9. **Suboptimal Parallel Granularity** (algorithm.rs:250-293)

Parallel initialization creates a vector of seeds first:

```rust
let seeds: Vec<u64> = (0..n_particles).map(|_| rng.u64(..)).collect();
```

**Problem**: Allocates unnecessary vector and may have poor work distribution.

**Fix**: Use `rayon::chunks` for better granularity control.

### 10. **String Allocation in Time Indexing** (address.rs:114)

```rust
let thread_key = format!("{}_{}", base.as_ref(), thread_id);
```

**Problem**: Allocates string for every thread-time address creation.

**Fix**: Pre-allocate common patterns or use more efficient encoding.

## Missing Features

### 11. **No Ancestor Sampling** (algorithm.rs)

Standard resampling doesn't condition on future observations.

**Problem**: For smoothing problems, ancestor sampling improves particle diversity.

**Fix**: Implement conditional SMC with ancestor sampling.

### 12. **No Adaptive Resampling** (algorithm.rs)

Fixed ESS threshold for all time steps:

```rust
if should_resample(particles.weights(), config.resampling_threshold)
```

**Problem**: Optimal threshold may vary with time or model dynamics.

**Fix**: Implement adaptive thresholds based on weight variance.

### 13. **StreamingSMC Not Implemented** (algorithm.rs:526-529)

```rust
Err(SMCError::Configuration("Streaming SMC not yet implemented".into()))
```

**Problem**: Online/streaming inference is a key SMC use case.

**Fix**: Implement incremental particle advancement and state management.

### 14. **No Metropolis-Hastings Moves** (algorithm.rs)

Particles are never refreshed after resampling.

**Problem**: Sample impoverishment - all particles may descend from single ancestor.

**Fix**: Add optional MCMC moves after resampling.

## Memory Inefficiencies

### 15. **Dense ParticleSet Allocation** (particle.rs:117-126)

Pre-allocates full capacity even if particles fail:

```rust
Self {
    traces: Vec::with_capacity(capacity),
    log_weights: Vec::with_capacity(capacity),
    values: Vec::with_capacity(capacity),
    count: 0,
    capacity,
}
```

**Problem**: Wastes memory if particle initialization fails.

**Fix**: Grow dynamically or use sparse representation.

### 16. **HashMap Default Hasher** (compact_trace.rs:94)

Uses FxHashMap correctly but with explicit `Default::default()`:

```rust
FxHashMap::with_capacity_and_hasher(capacity, Default::default())
```

**Problem**: Verbose - FxHashMap should have convenience constructor.

**Fix**: Add `FxHashMap::with_capacity(n)` helper.

## API Design Issues

### 17. **Inconsistent Error Handling** (algorithm.rs:276-292)

Failed particles get weight -∞ but still run the model:

```rust
Err(e) => {
    warn!("Particle initialization failed: {}", e);
    let mut ctx = SMCContext::new();
    if let Ok(value) = program(&mut ctx, observation, None, time) {
        particles.push(Particle {
            trace: ctx.clone_trace(),
            log_weight: f64::NEG_INFINITY,
            value,
        });
    }
}
```

**Problem**: Running model after failure is wasteful and may hide errors.

**Fix**: Either fail fast or implement proper particle recovery.

### 18. **Generic Particle Values Limit Uniqueness Check** (result.rs:190-194)

```rust
pub const fn unique_particles(&self) -> usize {
    // TODO: Implement proper uniqueness checking when T: Hash
    self.particles.len()
}
```

**Problem**: Cannot determine actual particle diversity without Hash bound.

**Fix**: Add specialized method with T: Hash + Eq bound.

### 19. **No Progress Callback** (algorithm.rs)

Progress only logged at fixed intervals:

```rust
if config.progress && t % std::cmp::max(1, n_obs / 20) == 0
```

**Problem**: No way for users to implement custom progress reporting.

**Fix**: Add optional progress callback in config.

## Documentation Issues

### 20. **Misleading Clone Documentation** (particle.rs:158)

Comment says cloning is necessary but should be avoided:

```rust
/// Returns `None` if index is out of bounds. This method clones
/// the particle components, which is necessary for some algorithms
/// but should be avoided in hot paths.
```

**Problem**: Doesn't explain when cloning is actually necessary.

**Fix**: Document specific use cases (e.g., particle genealogy).

### 21. **Missing Complexity Analysis** (resampling.rs)

Resampling strategies lack space complexity documentation.

**Problem**: Users can't make informed choices about memory usage.

**Fix**: Document space complexity for each algorithm.

## Algorithmic Improvements

### 22. **No Variance Reduction Techniques**

Basic SMC without variance reduction:

- No control variates
- No antithetic variables
- No quasi-Monte Carlo

**Fix**: Implement optional variance reduction techniques.

### 23. **Inefficient Binary Search Resampling** (resampling.rs:163-164)

```rust
let idx = cumsum.partition_point(|&x| x <= u).saturating_sub(1);
```

**Problem**: Binary search for each particle is O(N log N).

**Fix**: Use linear search with cursor for systematic/stratified.

### 24. **No Particle MCMC (PMCMC) Support**

Cannot use SMC within MCMC for parameter estimation.

**Problem**: Parameter learning requires SMC likelihood estimates within MCMC.

**Fix**: Add methods to extract likelihood estimates for PMCMC.

### 25. **Missing Parallel Resampling** (algorithm.rs:448-468)

Resampling is always sequential:

```rust
for &idx in indices {
    if let Some(p) = particles.get(idx) {
        new_particles.push(...);
    }
}
```

**Problem**: Bottleneck for large particle counts.

**Fix**: Implement parallel resampling with proper synchronization.

## Priority Fixes

1. **High**: Fix weight initialization (#2), marginal likelihood (#1), streaming SMC (#13)
2. **Medium**: Add ancestor sampling (#11), MCMC moves (#14), improve resampling efficiency (#7)
3. **Low**: API improvements (#18, #19), documentation (#20, #21), variance reduction (#22)

These issues should be addressed systematically, with correctness taking precedence over performance optimizations.
