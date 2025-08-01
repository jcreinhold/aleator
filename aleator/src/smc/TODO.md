# Sequential Monte Carlo Implementation TODO

## Performance Optimizations

### 1. **Parallel Initialization Granularity** (algorithm.rs:248-249) - MEDIUM PRIORITY

Current implementation creates a vector of seeds before parallel processing:

```rust
let seeds: Vec<u64> = (0..n_particles).map(|_| rng.u64(..)).collect();
```

**Problem**: Allocates unnecessary vector and may have poor work distribution for large particle counts.

**Fix**: Use `rayon::chunks` or `par_chunks` for better granularity control and reduced memory overhead.

### 2. **Cursor-Based Linear Search for Resampling** (resampling.rs:88-100) - MEDIUM PRIORITY

Systematic and stratified resampling use O(N) sequential search:

```rust
while cumsum < target && i < n {
    cumsum += weights[i];
    i += 1;
}
```

**Problem**: For systematic/stratified, targets are monotonically increasing. Current implementation restarts from beginning.

**Fix**: Maintain cursor position between iterations since targets increase monotonically.

### 3. **Error Handling in Particle Initialization** (algorithm.rs:276-292) - MEDIUM PRIORITY

Failed particles still run the model:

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

**Fix**: Either fail fast with proper error propagation or implement configurable particle recovery strategy.

### 4. **Trace Pooling for Memory Efficiency** (algorithm.rs) - MEDIUM PRIORITY

Each resampling clones traces, creating many duplicates:

**Problem**: After resampling, many particles share the same ancestor trace but store independent copies.

**Fix**: Implement trace pooling or copy-on-write to share common prefixes, reducing memory usage for deep traces.

## Feature Additions

### 5. **MCMC Rejuvenation Moves** (algorithm.rs) - LOW PRIORITY

Particles are never refreshed after resampling.

**Problem**: Sample impoverishment - all particles may descend from single ancestor after many resampling steps.

**Fix**: Add optional MCMC moves after resampling to diversify particles while maintaining target distribution.

### 6. **Ancestor Sampling for Smoothing** (algorithm.rs) - LOW PRIORITY

Standard resampling doesn't condition on future observations.

**Problem**: For smoothing problems, standard resampling can lead to poor particle diversity in historical states.

**Fix**: Implement conditional SMC with ancestor sampling for improved smoothing performance.

### 7. **Progress Callback API** (algorithm.rs:129-136) - LOW PRIORITY

Progress only logged at fixed intervals:

```rust
if config.progress && t % std::cmp::max(1, n_obs / 20) == 0
```

**Problem**: No way for users to implement custom progress reporting or early stopping.

**Fix**: Add optional progress callback in config:
```rust
pub type ProgressCallback<T> = Box<dyn Fn(usize, &ParticleSet<T>) -> bool>;
```

### 8. **Adaptive Resampling Thresholds** (algorithm.rs:181) - LOW PRIORITY

Fixed ESS threshold for all time steps:

```rust
if should_resample(particles.weights(), config.resampling_threshold)
```

**Problem**: Optimal threshold may vary with time or model dynamics.

**Fix**: Implement adaptive thresholds based on weight variance or ESS history.

### 9. **Variance Reduction Techniques** - LOW PRIORITY

Basic SMC without variance reduction:

- No control variates
- No antithetic variables  
- No quasi-Monte Carlo

**Fix**: Implement optional variance reduction techniques for improved efficiency.

### 10. **Particle MCMC (PMCMC) Support** - LOW PRIORITY

Cannot use SMC within MCMC for parameter estimation.

**Problem**: Parameter learning requires SMC likelihood estimates within MCMC.

**Fix**: Add methods to extract likelihood estimates and gradients for PMCMC algorithms.

## Documentation

### 11. **Complexity Analysis for Resampling** (resampling.rs)

Resampling strategies lack space complexity documentation.

**Problem**: Users can't make informed choices about memory usage.

**Fix**: Document both time and space complexity for each resampling algorithm.

### 12. **Generic Particle Uniqueness** (result.rs:190-194)

```rust
pub const fn unique_particles(&self) -> usize {
    // TODO: Implement proper uniqueness checking when T: Hash
    self.particles.len()
}
```

**Problem**: Cannot determine actual particle diversity without Hash bound.

**Fix**: Add specialized method with T: Hash + Eq bound for diversity metrics.

## Priority Summary

**Medium Priority** (Performance & Correctness):
1. Parallel initialization granularity
2. Cursor-based resampling search
3. Error handling improvements
4. Trace pooling/COW

**Low Priority** (Features & Enhancements):
5. MCMC rejuvenation
6. Ancestor sampling
7. Progress callbacks
8. Adaptive resampling
9. Variance reduction
10. PMCMC support
11. Documentation improvements
12. Particle uniqueness metrics

These improvements focus on real performance gains and missing features while maintaining mathematical correctness of the core SMC algorithm.