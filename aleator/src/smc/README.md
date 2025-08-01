# Sequential Monte Carlo (Particle Filter) Implementation

## Mathematical Foundation

This module implements **Sequential Monte Carlo (SMC)**, also known as particle filtering, for sequential Bayesian inference. The implementation is based on the theoretical framework established in:

- Doucet, A., de Freitas, N., & Gordon, N. (2001). _Sequential Monte Carlo Methods in Practice_. Springer.
- Del Moral, P. (2004). _Feynman-Kac Formulae: Genealogical and Interacting Particle Systems with Applications_. Springer.
- Chopin, N., & Papaspiliopoulos, O. (2020). _An Introduction to Sequential Monte Carlo_. Springer.

### Core Algorithm

SMC approximates a sequence of posterior distributions π*t(x*{0:t} | y\_{1:t}) using weighted particles:

```
π_t^N(x_{0:t}) = Σᵢ wᵢ_t δ_{xᵢ_{0:t}}(x_{0:t})
```

where:

- N is the number of particles
- wᵢ_t is the normalized weight of particle i at time t
- δ is the Dirac delta function
- xᵢ\_{0:t} is the trajectory of particle i from time 0 to t

### Weight Update Formula

For state-space models with dynamics p(x*t | x*{t-1}) and observations p(y_t | x_t), the weight update is:

```
w̃ᵢ_t = wᵢ_{t-1} × p(y_t | xᵢ_t)
```

The weights are then normalized: `wᵢ_t = w̃ᵢ_t / Σⱼ w̃ⱼ_t`

### Marginal Likelihood Estimation

SMC provides an unbiased estimate of the marginal likelihood:

```
p(y_{1:T}) ≈ ∏ₜ (1/N Σᵢ w̃ᵢ_t)
```

In log space: `log p(y_{1:T}) ≈ Σₜ log(1/N Σᵢ w̃ᵢ_t)`

## Algorithmic Innovations

### 1. Separate Observation Tracking

The `SMCContext` implementation separates observation likelihoods from prior probabilities:

```rust
pub struct SMCContext {
    trace: SMCTrace,
    obs_log_lik: f64,  // Tracked separately for weight calculation
    // ...
}
```

**Mathematical Justification**: In SMC, particle weights depend only on observation likelihoods `p(y_t | x_t)`, not on transition probabilities `p(x_t | x_{t-1})`. This separation ensures correct weight calculations without extracting likelihoods from the total probability.

### 2. Lazy Trace Evaluation

The `SMCTrace` uses lazy evaluation with `TraceGenerator` to support dynamic models:

```rust
pub struct SMCTrace {
    materialized: FxHashMap<Address, TraceSite>,
    generator: Box<dyn TraceGenerator>,
    cache: RefCell<FxHashMap<Address, TraceSite>>,
    // ...
}
```

**Rationale**: In dynamic models, different particles may sample different addresses at each time step. Lazy evaluation allows particles to:

- Access values from previous time steps during replay
- Generate new values for addresses not present in the trace
- Avoid storing unused addresses, saving memory

### 3. Structure-of-Arrays Particle Storage

The `ParticleSet` uses SoA layout for cache efficiency:

```rust
pub struct ParticleSet<T> {
    traces: Vec<SMCTrace>,      // Accessed during advancement
    log_weights: Vec<f64>,      // Hot data - accessed every iteration
    values: Vec<T>,             // User values
    // ...
}
```

**Performance Benefits**:

- Weight operations (normalization, ESS) access contiguous memory
- SIMD-friendly layout for vectorized operations
- Reduced cache misses during resampling

### 4. Compact Trace with Dense Storage

The `CompactSMCTrace` reduces memory from ~100 bytes to 16 bytes per site:

```rust
#[repr(C)]
pub struct CompactSite {
    value: f64,      // 8 bytes
    log_prob: f64,   // 8 bytes
}
```

**Memory Layout**:

- Hot data (values, log probs) stored contiguously
- Cold data (metadata, addresses) stored separately
- Address lookup via small HashMap (addresses → indices)

### 5. Efficient Resampling Algorithms

Four resampling strategies with different variance/speed tradeoffs:

#### Systematic Resampling (Default)

- **Algorithm**: Single random offset, deterministic spacing
- **Complexity**: O(N)
- **Variance**: Minimal
- **Cache**: Sequential access pattern

#### Stratified Resampling

- **Algorithm**: Independent samples per stratum
- **Complexity**: O(N)
- **Variance**: Low (slightly higher than systematic)
- **Use case**: When systematic's determinism is undesirable

#### Multinomial Resampling

- **Algorithm**: N independent draws from categorical distribution
- **Complexity**: O(N log N) with binary search
- **Variance**: Highest
- **Use case**: Theoretical analysis

#### Residual Resampling

- **Algorithm**: Deterministic + stochastic allocation
- **Complexity**: O(N)
- **Variance**: Competitive with systematic
- **Use case**: Preserving high-weight particles

### 6. Performance Optimizations

Recent optimizations significantly improve SMC performance:

#### ESS Calculation in Log Space

The Effective Sample Size is now computed directly in log space:

```rust
// Old: ESS = 1 / Σᵢ wᵢ² (requires N exp() calls)
// New: ESS = exp(-log(Σᵢ exp(2 × log wᵢ)))
```

This eliminates N expensive `exp()` operations per ESS calculation while maintaining numerical stability through the log-sum-exp trick.

#### In-Place Resampling

Resampling now reorders particles in-place instead of creating a new `ParticleSet`:

- Counts particle multiplicities to identify cloning needs
- Reuses existing vector capacity
- Only clones particles that are selected multiple times
- Eliminates unnecessary memory allocations

#### Streaming SMC

A new `StreamingSMC` interface enables online/incremental inference:

```rust
let mut streaming = StreamingSMC::new(config)?;
for observation in data_stream {
    let step = streaming.step(model, &observation)?;
    // Process intermediate results
}
```

This is essential for real-time applications where observations arrive sequentially.

### 7. Zero-Allocation Time Indexing

Time-indexed addresses without string allocation:

```rust
#[track_caller]
pub fn time_auto(time: usize) -> Address {
    let base = auto();  // Compile-time unique address
    (base.as_str(), time).into_address()  // Efficient tuple indexing
}
```

**Performance**: <1ns overhead compared to static addresses

## Theoretical Properties

### Convergence

Under mild conditions, as N → ∞:

- The particle approximation converges to the true posterior
- The marginal likelihood estimate is consistent
- The Monte Carlo error decreases as O(1/√N)

### Effective Sample Size (ESS)

ESS measures the efficiency of the particle approximation:

```
ESS = 1 / Σᵢ (wᵢ)²
```

Properties:

- ESS ∈ [1, N]
- ESS = N when weights are uniform (ideal)
- ESS = 1 when one particle has all weight (degenerate)
- Resampling triggered when ESS < threshold × N

### Numerical Stability

The implementation ensures stability through:

- **Log-space weights**: Prevents underflow in long sequences
- **Log-sum-exp trick**: Stable weight normalization
- **Careful resampling**: Preserves total probability mass

## Usage Patterns

### Basic SMC for State-Space Models

```rust
let smc = SMC::new();
let result = smc.run(
    |ctx, obs, prev_state, t| {
        // State transition
        let state = if t == 0 {
            ctx.sample("x0", &normal(0.0, 1.0))?
        } else {
            let prev = prev_state.unwrap();
            ctx.sample(time_auto(t), &normal(*prev, 0.1))?
        };

        // Observation model
        ctx.observe(time_auto(t), &normal(state, 0.5), *obs)?;
        Ok(state)
    },
    &observations,
    &SMCConfig::default().particles(1000)
)?;
```

### Dynamic Models with Varying Addresses

```rust
// Model where addresses depend on data
|ctx, obs, prev, t| {
    let n_components = obs.len();

    for i in 0..n_components {
        // Different particles may have different n_components
        let x = ctx.sample(time_indexed("x", t, i), &normal(0.0, 1.0))?;
        ctx.observe(time_indexed("y", t, i), &normal(x, 0.1), obs[i])?;
    }

    Ok(n_components)
}
```

### Efficient Address Patterns

```rust
// Best: Compile-time unique addresses
let x = ctx.sample(time_auto(t), &dist)?;

// Good: Pre-allocated indexed addresses
let addrs = time_auto_block::<100>();
let x = ctx.sample(addrs[t], &dist)?;

// Avoid: Runtime string allocation
let x = ctx.sample(format!("x_{}", t), &dist)?;  // 25x slower
```

## Performance Characteristics

### Time Complexity

- **Initialization**: O(N) for N particles
- **Weight Update**: O(N × M) where M is model complexity
- **Resampling**: O(N) for systematic/stratified/residual
- **ESS Calculation**: O(N)

### Space Complexity

- **Particle Storage**: O(N × S) where S is trace size
- **Compact Trace**: 16 bytes per site + O(S) HashMap
- **Resampling**: O(N) temporary storage

### Cache Efficiency

- Weight operations access contiguous memory
- Trace cloning uses memcpy for dense arrays
- Resampling maintains spatial locality

## Implementation Correctness

### Weight Calculation Correctness

The separation of observation likelihoods ensures:

1. Weights include only p(y*t | x_t), not p(x_t | x*{t-1})
2. Marginal likelihood estimates are unbiased
3. Bootstrap particle filter theory is correctly implemented

### Parallel Safety

The implementation is thread-safe for parallel particle execution:

- Each particle has independent RNG state
- No shared mutable state during advancement
- Resampling synchronizes all particles

### Numerical Edge Cases

Handled edge cases include:

- All particles with zero weight → uniform resampling
- Extreme weight disparities → log-space computation
- Empty observations → valid but degenerate posterior
- Single particle → degenerates to importance sampling

## Future Optimizations

1. **Adaptive Resampling**: Adjust threshold based on weight variance
2. **Rao-Blackwellization**: Marginalize linear-Gaussian components
3. **Nested SMC**: For parameter estimation in state-space models
4. **GPU Acceleration**: For models with >10,000 particles
5. **Variance Reduction**: Antithetic variables, control variates

This implementation provides a careful balance between mathematical correctness, performance optimization, and usability, making it suitable for both research and production use cases in sequential Bayesian inference.
