# Sequential Monte Carlo Implementation TODO

## Completed Tasks (as of 2025-08-01)

The following high-priority tasks have been successfully implemented:

1. **ESS Calculation in Log Space** ✅
   - Implemented in `weights.rs` using log-sum-exp trick
   - Eliminates N expensive exp() operations per ESS calculation
   - Maintains numerical stability

2. **In-Place Resampling** ✅
   - Implemented in `algorithm.rs::resample_particles()`
   - Reorders particles in-place with minimal allocations
   - Only clones multiply-selected particles

3. **Streaming SMC Interface** ✅
   - Implemented as `StreamingSMC` in `algorithm.rs`
   - Enables online/incremental inference
   - Essential for real-time applications

## Performance Optimizations

### 1. **Parallel Initialization Thread Pool** (algorithm.rs:272-337) - MEDIUM PRIORITY

Current implementation uses std::thread with manual work distribution:

```rust
let chunk_size = n_particles.div_ceil(num_threads);
let thread_seeds: Vec<u64> = (0..num_threads).map(|_| rng.u64(..)).collect();
```

**Problem**: Creates threads on demand rather than using a thread pool, and pre-allocates seed vector.

**Fix**: Consider using a thread pool (e.g., crossbeam or threadpool crate) for better thread reuse.

### 2. **Cursor-Based Linear Search for Resampling** (resampling.rs:88-105) - MEDIUM PRIORITY

Systematic and stratified resampling use O(N) sequential search:

```rust
while cumsum < target && i < n {
    if let Some(&weight) = weights.get(i) {
        cumsum += weight;
        i = i.saturating_add(1);
    }
}
```

**Problem**: For systematic/stratified, targets are monotonically increasing but search restarts from 0.

**Fix**: Maintain cursor position between iterations:

```rust
let mut cursor = 0;
for j in 0..n {
    let target = u + j as f64 / n as f64;
    while cursor < n && cumsum < target {
        cumsum += weights[cursor];
        cursor += 1;
    }
    indices.push(cursor.saturating_sub(1));
}
```

### 3. **Trace Pooling for Memory Efficiency** - MEDIUM PRIORITY

After resampling, many particles share identical ancestor traces but store independent copies.

**Problem**: Memory usage grows linearly with particle count × trace depth.

**Fix**: Implement trace pooling or copy-on-write:

- Use Arc<TraceSite> for immutable sharing
- Clone only when modifying a shared trace
- Consider persistent data structures for structural sharing

### 4. **Progress Callback API** (config.rs:99-100) - MEDIUM PRIORITY

Progress callback type is defined but not fully integrated:

```rust
pub progress_callback: Option<ProgressCallback>,
```

**Problem**: Callback is invoked in algorithm but could be more flexible.

**Fix**: Enhance callback with richer information:

```rust
pub type ProgressCallback = Box<dyn Fn(&SMCProgress) -> ControlFlow<()> + Send + Sync>;

pub struct SMCProgress {
    pub time: usize,
    pub particles: &ParticleSet<T>,
    pub ess: f64,
    pub resampled: bool,
    pub log_marginal_likelihood: f64,
}
```

## Feature Additions

### 5. **MCMC Rejuvenation Moves** - LOW PRIORITY

Particles are never refreshed after resampling, leading to sample impoverishment.

**Problem**: All particles may descend from single ancestor after many resampling steps.

**Fix**: Add optional MCMC kernel after resampling:

```rust
pub trait RejuvenationKernel<T> {
    fn apply(&self, particle: &mut Particle<T>, rng: &mut Rng) -> Result<(), SMCError>;
}
```

### 6. **Ancestor Sampling for Smoothing** - LOW PRIORITY

Standard resampling doesn't condition on future observations.

**Problem**: Poor particle diversity in historical states for smoothing problems.

**Fix**: Implement conditional SMC with ancestor sampling:

- Resample ancestor indices based on p(aₜ | xₜ₊₁, yₜ₊₁)
- Requires backward kernel specification

### 7. **Adaptive Resampling Thresholds** - LOW PRIORITY

Fixed ESS threshold for all time steps:

```rust
if should_resample(particles.weights(), config.resampling_threshold)
```

**Problem**: Optimal threshold varies with model dynamics and observation informativeness.

**Fix**: Implement adaptive strategies:

- Track ESS volatility over time
- Adjust threshold based on weight variance
- Consider observation likelihood spread

### 8. **Variance Reduction Techniques** - LOW PRIORITY

Basic SMC without variance reduction techniques.

**Opportunities**:

- **Rao-Blackwellization**: Marginalize linear-Gaussian substructure
- **Auxiliary Particle Filter**: Look-ahead for better proposals
- **Antithetic/QMC**: Quasi-random numbers for particle initialization

### 9. **Particle MCMC (PMCMC) Support** - LOW PRIORITY

Cannot use SMC within MCMC for parameter estimation.

**Requirements**:

- Extract unbiased likelihood estimates
- Support for ancestor tracing
- Gradient computation for HMC variants

**Fix**: Add PMCMC-compatible interface:

```rust
pub struct PMCMCResult {
    pub log_likelihood: f64,
    pub gradient: Option<Vec<f64>>,
    pub particles: Vec<Particle<T>>,
}
```

## Code Quality Improvements

### 10. **Generic Particle Uniqueness** (result.rs:189-224)

The `unique_particles()` method returns total count without checking uniqueness:

```rust
pub const fn unique_particles(&self) -> usize {
    self.particles.len()
}
```

**Fix**: Already implemented as `unique_particles_with_hash()` for T: Hash + Eq. Consider deprecating the generic version or renaming for clarity.

### 11. **Error Recovery in Parallel Initialization** (algorithm.rs:340-381)

Failed particle initialization continues with NEG_INFINITY weights.

**Problem**: May hide systematic errors, unclear failure modes.

**Fix**: Implement configurable error strategies:

```rust
pub enum ParticleFailureStrategy {
    FailFast,           // Stop on first error
    ContinueWithZeroWeight,  // Current behavior
    RetryWithNewSeed(usize), // Retry failed particles
}
```

## Priority Summary

**Medium Priority** (Performance & Memory):

1. Parallel initialization thread pool
2. Cursor-based resampling search
3. Trace pooling/copy-on-write
4. Enhanced progress callback API

**Low Priority** (Advanced Features): 5. MCMC rejuvenation moves 6. Ancestor sampling for smoothing 7. Adaptive resampling thresholds 8. Variance reduction techniques 9. PMCMC support

**Code Quality** (Minor Improvements): 10. Particle uniqueness API clarity 11. Error recovery strategies

## Notes

- The core SMC algorithm is mathematically correct and well-optimized
- Recent improvements (ESS in log space, in-place resampling, streaming) have addressed the highest priority performance issues
- Remaining tasks focus on advanced features and further optimizations
- Memory efficiency (trace pooling) is the highest impact remaining optimization

Last updated: 2025-08-01
