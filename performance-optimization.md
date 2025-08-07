# Performance Optimization Plan

## Executive Summary

After thorough investigation of the performance bottlenecks identified in COMPREHENSIVE_PERFORMANCE_ANALYSIS.md, this document presents multiple optimization strategies with their trade-offs and recommended implementation plans. The investigation reveals that some previously identified bottlenecks have already been addressed (CompactDistribution now uses stack allocation), while others remain critical optimization opportunities.

## Critical Bottleneck Analysis

### 1. Gradient Computation Vec Allocation (HIGHEST PRIORITY)

**Current Status**: CONFIRMED - Still allocating `vec![0.0; num_params]` every NUTS iteration

**Location**: `aleator/src/autodiff/nuts_adapter.rs:87`

```rust
// Current problematic code:
pub fn get_log_prob_and_gradient(&mut self, grad_out: &mut [f64]) -> f64 {
    let mut gradient = vec![0.0; self.num_params]; // ALLOCATION HOT PATH!
    // ... compute gradient ...
    grad_out.copy_from_slice(&gradient);
}
```

**Impact**: 167-432% performance regression in gradient computation benchmarks

#### Solution Options

##### Option A: Thread-Local Buffer Pool (RECOMMENDED)

```rust
thread_local! {
    static GRADIENT_BUFFER: RefCell<Vec<f64>> = RefCell::new(Vec::new());
}

impl GradientContext {
    pub fn get_log_prob_and_gradient(&mut self, grad_out: &mut [f64]) -> f64 {
        GRADIENT_BUFFER.with(|buf| {
            let mut buffer = buf.borrow_mut();
            buffer.resize(self.num_params, 0.0);
            // Use buffer for computation
            grad_out.copy_from_slice(&buffer);
        })
    }
}
```

**Pros**:

- Zero allocations after first use
- Thread-safe without locks
- Minimal code changes

**Cons**:

- Thread-local storage overhead (~5ns access)
- Memory per thread (but bounded)

##### Option B: SmallVec with Stack Allocation

```rust
use smallvec::SmallVec;

pub fn get_log_prob_and_gradient(&mut self, grad_out: &mut [f64]) -> f64 {
    let mut gradient: SmallVec<[f64; 32]> = smallvec![0.0; self.num_params];
    // ... compute ...
    grad_out.copy_from_slice(&gradient);
}
```

**Pros**:

- Stack allocation for dimensions ≤ 32
- No thread-local overhead
- Better cache locality

**Cons**:

- Still allocates for large dimensions
- Slightly larger stack usage

##### Option C: Direct Computation into Output Buffer

```rust
pub fn get_log_prob_and_gradient(&mut self, grad_out: &mut [f64]) -> f64 {
    // Zero the output buffer
    grad_out.fill(0.0);
    // Compute directly into grad_out
    self.compute_gradient_into(grad_out);
    self.log_prob
}
```

**Pros**:

- Zero allocations
- Optimal memory usage
- Best performance

**Cons**:

- Requires refactoring gradient computation
- More complex implementation

### 2. MCMCContext::observe Optimization (MEDIUM PRIORITY)

**Current Status**: PARTIALLY OPTIMIZED - CompactDistribution creation is now stack-allocated, but still called on every observe

**Location**: `aleator/src/metropolis_hastings/context.rs`

#### Solution Options

##### Option A: Distribution Caching by Type (RECOMMENDED)

```rust
struct MCMCContext {
    // Cache last N distributions by type
    dist_cache: [Option<(TypeId, CompactDistribution)>; 8],
    cache_index: usize,
}

impl MCMCContext {
    pub fn observe<D: Distribution>(&mut self, ...) {
        let type_id = D::TYPE_ID;

        // Check cache
        if let Some(cached) = self.dist_cache.iter()
            .find(|entry| entry.map(|(id, _)| id == type_id).unwrap_or(false)) {
            // Use cached CompactDistribution
        } else {
            let compact = CompactDistribution::from_distribution(distribution);
            // Update cache (ring buffer style)
            self.dist_cache[self.cache_index % 8] = Some((type_id, compact));
            self.cache_index += 1;
        }
    }
}
```

**Pros**:

- Avoids repeated creation for same distribution types
- Small fixed memory overhead
- Works well with typical model patterns

**Cons**:

- Cache misses for varied distributions
- Slightly more complex logic

##### Option B: Inline CompactDistribution Creation

```rust
#[inline(always)]
pub fn observe<D: Distribution>(&mut self, ...) {
    // Ensure all CompactDistribution methods are inlined
    let compact = CompactDistribution::from_distribution(distribution);
    // ...
}
```

**Pros**:

- Simple implementation
- Compiler can optimize better
- No memory overhead

**Cons**:

- Still performs the work every time
- Limited improvement potential

### 3. Beta Sampling Optimization (MEDIUM PRIORITY)

**Current Status**: NEEDS OPTIMIZATION - Using basic algorithms, missing fast paths

**Location**: `aleator-core/src/sampling/rng.rs`

#### Solution Options

##### Option A: Cheng's BB Algorithm (RECOMMENDED)

```rust
pub fn beta_with_rng(alpha: f64, beta: f64, rng: &mut Rng) -> f64 {
    // Fast paths for common cases
    match (alpha, beta) {
        (1.0, 1.0) => rng.f64(),
        (0.5, 0.5) => {
            // Arcsine distribution - special fast path
            let u = rng.f64();
            (u * std::f64::consts::PI).sin().powi(2)
        }
        (a, b) if a > 1.0 && b > 1.0 => {
            // Cheng's BB algorithm for a,b > 1
            let sum = a + b;
            let min = a.min(b);
            let max = a.max(b);
            let lambda = min + max - 2.0;
            let c = min / lambda;

            loop {
                let u1 = rng.f64();
                let u2 = rng.f64();
                let v = c.ln() + (u1 / (1.0 - u1)).ln();
                let w = min * v.exp();
                if sum * (sum * u2).ln() <= lambda * v + min - w {
                    return if min == a { w / sum } else { 1.0 - w / sum };
                }
            }
        }
        _ => /* existing implementation */
    }
}
```

**Pros**:

- 2-3x faster for common parameter ranges
- Well-tested algorithm
- Maintains numerical accuracy

**Cons**:

- More complex code
- Slightly larger binary size

##### Option B: SIMD Vectorized Sampling

```rust
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn beta_sample_batch(alpha: f64, beta: f64, out: &mut [f64], rng: &mut Rng) {
    unsafe {
        // Sample 4 values at once using AVX2
        let alpha_vec = _mm256_set1_pd(alpha);
        let beta_vec = _mm256_set1_pd(beta);
        // ... vectorized implementation
    }
}
```

**Pros**:

- 4x throughput for batch sampling
- Excellent for Monte Carlo

**Cons**:

- Platform-specific code
- Complex implementation
- Only helps batch operations

### 4. Memory Pool Optimization (LOW PRIORITY)

**Current Status**: PARTIALLY IMPLEMENTED - Memory pools exist but underutilized

#### Solution Options

##### Option A: Global Arena Allocator

```rust
pub struct ArenaPool {
    arenas: Vec<Arena>,
    current: usize,
}

thread_local! {
    static ARENA: RefCell<ArenaPool> = RefCell::new(ArenaPool::new());
}

// Use for all temporary allocations
ARENA.with(|pool| {
    let mut pool = pool.borrow_mut();
    let arena = pool.get_arena();
    // Allocate from arena
});
```

**Pros**:

- Eliminates allocation overhead
- Better cache locality
- Predictable memory usage

**Cons**:

- Requires careful lifetime management
- More complex API

## Implementation Plan

### Phase 1: Critical Fixes (Week 1)

1. **Implement gradient buffer pooling (Option A)**
   - Add thread-local gradient buffer
   - Modify `get_log_prob_and_gradient`
   - Run benchmarks to verify improvement
   - Expected impact: Restore 350ns → 130ns for 2D

### Phase 2: Hot Path Optimizations (Week 2)

1. **Implement distribution caching in MCMCContext**
   - Add small LRU cache for CompactDistribution
   - Profile cache hit rates
   - Expected impact: 10-15% reduction in observe overhead

2. **Optimize beta sampling with Cheng's algorithm**
   - Implement BB algorithm
   - Add fast paths for common parameters
   - Expected impact: 2x speedup for beta sampling

### Phase 3: Architecture Improvements (Week 3)

1. **Direct gradient computation into output buffers**
   - Refactor gradient computation to avoid intermediate allocations
   - Expected impact: Additional 10-20% improvement

2. **SIMD optimizations for high dimensions**
   - Implement AVX2/NEON paths for vector operations
   - Expected impact: 2-4x for D > 32

### Phase 4: Profiling and Validation (Week 4)

1. Run comprehensive benchmarks
2. Profile with pprof to verify improvements
3. Statistical validation of sampling correctness
4. Memory usage analysis

## Performance Targets

| Component                  | Current         | Target          | Expected Improvement |
| -------------------------- | --------------- | --------------- | -------------------- |
| Gradient Computation (2D)  | 348ns           | 130ns           | 62% faster           |
| Gradient Computation (32D) | 3.29µs          | 1.0µs           | 69% faster           |
| MCMCContext::observe       | 21ms/100k       | 15ms/100k       | 28% faster           |
| Beta Sampling              | 25% of hot path | 10% of hot path | 60% faster           |
| Overall MCMC Hot Path      | 85ms/100k       | 50ms/100k       | 41% faster           |

## Risk Mitigation

1. **Correctness**: Each optimization will include:
   - Unit tests for numerical accuracy
   - Property-based tests for statistical properties
   - Differential testing against current implementation

2. **Performance Regression**:
   - Benchmark before and after each change
   - Use cargo-criterion for statistical significance
   - Keep optimization behind feature flags initially

3. **Platform Compatibility**:
   - Provide fallback implementations for SIMD
   - Test on x86_64, ARM64, and WASM targets
   - Use portable_simd when stabilized

## Compiler Optimization Strategies

### Profile-Guided Optimization (PGO)

```bash
# Generate profile data
RUSTFLAGS="-Cprofile-generate=/tmp/pgo" cargo build --release
./target/release/benchmark_suite
rustflags="-Cprofile-use=/tmp/pgo" cargo build --release
```

Expected: 10-20% overall improvement

### Link-Time Optimization (LTO)

```toml
[profile.release]
lto = "fat"
codegen-units = 1
```

Expected: 5-10% improvement, longer compile times

### Target CPU Optimizations

```toml
[build]
rustflags = ["-C", "target-cpu=native"]
```

Expected: 5-15% improvement for local builds

## Success Metrics

1. **Primary**: Gradient computation regression fixed (return to baseline)
2. **Secondary**: 40% overall MCMC hot path improvement
3. **Tertiary**: Memory usage predictable and bounded
4. **Quality**: Zero statistical accuracy degradation

## Conclusion

The investigation reveals that the gradient computation Vec allocation is the most critical bottleneck, directly causing the 167-432% performance regression. The CompactDistribution bottleneck has already been addressed through stack allocation. Beta sampling and observe optimizations remain valuable improvements. Following this plan should restore and exceed baseline performance while maintaining correctness and code quality.
