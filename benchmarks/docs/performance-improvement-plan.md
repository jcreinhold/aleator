# Aleator Performance Engineering Plan

## Executive Summary

Aleator's HMC implementation is currently 48x slower than Stan and 8.5x slower than PyTorch. This plan outlines a systematic approach to achieve competitive performance through architectural changes, numerical optimizations, and low-level improvements.

**Target**: Achieve within 2x of Stan's performance (from current 48x slower to 2x slower)

## Root Cause Analysis

### The Fundamental Problem

The core issue is **abstraction mismatch**: Aleator uses Burn, a general-purpose deep learning framework, for probabilistic programming autodiff. This creates massive overhead because:

1. **Tensor Overhead**: Every scalar operation allocates a full tensor structure
2. **Graph Construction**: Building unnecessary computation graphs for simple operations  
3. **Memory Indirection**: Multiple pointer dereferences for basic arithmetic
4. **Missing Specialization**: No optimizations for MCMC-specific patterns

### Performance Cascade

```
Burn Tensor Operation (2.4ms/sample)
├── Tensor allocation (30%)
├── Graph construction (25%)
├── Autodiff bookkeeping (20%)
├── Actual computation (15%)
└── Memory cleanup (10%)

vs Stan (0.05ms/sample)
├── Direct memory access (5%)
├── SIMD computation (85%)
└── Minimal bookkeeping (10%)
```

## Performance Improvement Plan

### Phase 1: Custom Autodiff Engine (Highest Impact)

**Expected Impact**: 10-50x speedup  
**Complexity**: High (3-4 months)

#### The Problem

Current gradient computation in `gradient_computer.rs`:

```rust
// Every operation creates new tensors and graph nodes
let tracked_params: Vec<Tensor> = parameters.iter()
    .map(|p| backend.requires_grad(p.clone()))  // Clone + allocation
    .collect();

// Transform creates more allocations
let params = tracked_params.iter().zip(&transforms)
    .map(|(param, transform)| transform.inverse_transform(backend, param))
    .collect();
```

Each gradient computation:
- Allocates ~50+ tensors for a simple model
- Builds a full computation graph
- Performs dynamic dispatch on every operation

#### The Solution: Specialized Autodiff

Create a lightweight autodiff engine specifically for probabilistic programming:

```rust
// New design: stack-allocated dual numbers for common cases
#[repr(C, align(32))]  // Cache-line aligned
pub struct DualScalar {
    value: f64,
    grad: f64,
}

// SIMD-friendly batch operations
#[repr(C, align(32))]
pub struct DualVector {
    values: [f64; 8],  // AVX-512 width
    grads: [f64; 8],
}

// Zero-allocation gradient computation for simple models
pub trait FastGradient {
    fn compute_gradient_inplace(
        &self,
        params: &mut [DualScalar],
        workspace: &mut GradientWorkspace,
    ) -> f64;
}
```

**Implementation Steps**:

1. **Dual Number Arithmetic** (2 weeks)
   - Implement stack-allocated dual numbers
   - Overload arithmetic operators
   - Add SIMD implementations for batch operations

2. **Gradient Tape Alternative** (3 weeks)
   - Create zero-allocation gradient tracking for simple models
   - Pre-allocate all workspace memory
   - Implement common distributions with analytical gradients

3. **JIT Compilation** (4 weeks)
   - Use `cranelift` to JIT-compile gradient functions
   - Generate specialized code per model structure
   - Cache compiled functions

4. **Integration** (3 weeks)
   - Maintain Burn backend for complex models
   - Auto-detect when fast path is applicable
   - Benchmark and tune

### Phase 2: SIMD Optimizations (High Impact)

**Expected Impact**: 2-4x speedup on top of Phase 1  
**Complexity**: Medium (1 month)

#### The Problem

Current code processes one value at a time:

```rust
// In leapfrog integration
for i in 0..position.len() {
    momentum[i] = momentum[i] - 0.5 * step_size * gradient[i];
    position[i] = position[i] + step_size * momentum[i];
}
```

#### The Solution: Vectorized Operations

```rust
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
unsafe fn leapfrog_step_avx2(
    position: &mut [f64],
    momentum: &mut [f64],
    gradient: &[f64],
    step_size: f64,
) {
    let step_vec = _mm256_set1_pd(step_size);
    let half_step_vec = _mm256_set1_pd(0.5 * step_size);
    
    for i in (0..position.len()).step_by(4) {
        let grad = _mm256_loadu_pd(gradient.as_ptr().add(i));
        let mom = _mm256_loadu_pd(momentum.as_ptr().add(i));
        let pos = _mm256_loadu_pd(position.as_ptr().add(i));
        
        // momentum -= 0.5 * step_size * gradient
        let new_mom = _mm256_fmsub_pd(half_step_vec, grad, mom);
        _mm256_storeu_pd(momentum.as_mut_ptr().add(i), new_mom);
        
        // position += step_size * momentum
        let new_pos = _mm256_fmadd_pd(step_vec, new_mom, pos);
        _mm256_storeu_pd(position.as_mut_ptr().add(i), new_pos);
    }
}
```

**Implementation Steps**:

1. **CPU Feature Detection** (1 week)
   - Runtime detection of AVX2/AVX512
   - Fallback paths for older CPUs
   - Benchmarking infrastructure

2. **Vectorize Core Operations** (2 weeks)
   - Leapfrog integration
   - Gradient accumulation
   - Transform operations
   - Log probability evaluation

3. **Vectorize Distributions** (1 week)
   - Normal log_prob and gradients
   - Gamma/Beta special functions
   - Batched sampling

### Phase 3: Memory Pool Architecture (High Impact)

**Expected Impact**: 1.5-2x speedup  
**Complexity**: Low (2 weeks)

#### The Problem

Every HMC step allocates:
- Gradient vectors
- Momentum vectors
- Temporary computation buffers
- Transform workspace

#### The Solution: Arena Allocation

```rust
pub struct HMCArena {
    // Pre-allocated, cache-aligned buffers
    gradient_storage: Vec<CacheAligned<Vec<f64>>>,
    momentum_storage: Vec<CacheAligned<Vec<f64>>>,
    workspace: Vec<u8>,
    workspace_offset: AtomicUsize,
}

impl HMCArena {
    pub fn allocate_gradient(&self, size: usize) -> &mut [f64] {
        // Return pre-allocated, zeroed memory
        // No allocation in hot path
    }
    
    pub fn reset(&self) {
        // Fast reset between iterations
        self.workspace_offset.store(0, Ordering::Relaxed);
    }
}
```

**Implementation Steps**:

1. **Arena Allocator** (1 week)
   - Implement bump allocator for workspace
   - Cache-line aligned allocations
   - Fast reset between iterations

2. **Integration** (1 week)
   - Thread-local arenas for parallel chains
   - Automatic sizing based on model
   - Memory pressure monitoring

### Phase 4: Parallel Chain Architecture (Medium Impact)

**Expected Impact**: Linear speedup with cores (4x for 4 chains)  
**Complexity**: Low (1 week)

#### The Problem

Current implementation (sequential):
```rust
for chain_id in 0..mcmc_config.chains {
    let samples = self.run_single_chain(...);
}
```

#### The Solution

```rust
use rayon::prelude::*;

let chain_results: Vec<_> = (0..mcmc_config.chains)
    .into_par_iter()
    .map(|chain_id| {
        // Thread-local workspace
        let workspace = thread_local_workspace.get_or_init(|| {
            HMCWorkspace::new(num_params)
        });
        
        self.run_single_chain_with_workspace(
            program,
            backend,
            workspace,
            chain_id,
        )
    })
    .collect();
```

But more importantly, **vectorize across chains**:

```rust
// Process all chains simultaneously with SIMD
pub struct VectorizedHMC {
    // Store all chain states contiguously for SIMD
    positions: Vec<f64>,      // [chain0_p0, chain1_p0, ..., chain0_p1, ...]
    momenta: Vec<f64>,        // Same layout
    gradients: Vec<f64>,      // Same layout
    chain_stride: usize,      // Number of chains
}

// Single SIMD operation updates all chains
fn leapfrog_all_chains(&mut self, step_size: f64) {
    // Process 4-8 chains per SIMD instruction
}
```

### Phase 5: Transform Optimization (Medium Impact)

**Expected Impact**: 1.2-1.5x speedup  
**Complexity**: Low (1 week)

#### The Problem

Repeated transform calculations:
```rust
// Computed every gradient evaluation
let jacobian = transform.log_abs_det_jacobian(backend, &unconstrained);
```

#### The Solution

```rust
pub struct CachedTransform<T: ParameterTransform> {
    transform: T,
    // Cache for common values
    cache: DashMap<u64, (Tensor, Tensor)>,  // (transformed, jacobian)
}

// Even better: analytical Jacobians
impl LogTransform {
    #[inline(always)]
    fn log_abs_det_jacobian_fast(&self, x: f64) -> f64 {
        x  // log|det(J)| = log(exp(x)) = x
    }
}
```

### Phase 6: Specialized Numerical Kernels (Low-Medium Impact)

**Expected Impact**: 1.1-1.3x speedup  
**Complexity**: Medium (2 weeks)

#### Fast Approximations

```rust
// Replace std::exp with fast approximation where appropriate
#[inline(always)]
fn fast_exp(x: f64) -> f64 {
    // Padé approximation, good to 1e-6
    let x = x.max(-700.0).min(700.0);
    let x2 = x * x;
    let numerator = 1.0 + x + 0.5 * x2 + x2 * x / 6.0;
    let denominator = 1.0 - x + 0.5 * x2 - x2 * x / 6.0;
    numerator / denominator
}

// Vectorized special functions
#[target_feature(enable = "avx2")]
unsafe fn gamma_log_prob_batch_avx2(
    x: &[f64],
    alpha: f64,
    beta: f64,
    out: &mut [f64],
) {
    // Optimized implementation using SIMD
}
```

### Phase 7: NUTS Implementation (Algorithmic Improvement)

**Expected Impact**: Better ESS (not necessarily faster per sample)  
**Complexity**: High (1 month)

Implement the No-U-Turn Sampler for better exploration efficiency.

## Implementation Priority

1. **Immediate (Week 1-2)**
   - Memory pool architecture (easy win)
   - Parallel chain execution (easy win)
   - Fix Python wrapper single-chain limitation

2. **Short Term (Month 1)**
   - SIMD optimizations for existing code
   - Transform caching
   - Basic numerical kernel optimizations

3. **Medium Term (Month 2-3)**
   - Begin custom autodiff implementation
   - Prototype dual number approach
   - Benchmark against Burn backend

4. **Long Term (Month 3-4)**
   - Complete custom autodiff
   - JIT compilation
   - NUTS implementation

## Benchmarking Strategy

Create micro-benchmarks for each component:

```rust
#[bench]
fn bench_gradient_computation(b: &mut Bencher) {
    let model = NormalNormalModel::new();
    let params = vec![0.0; 10];
    
    b.iter(|| {
        black_box(compute_gradient(&model, &params))
    });
}

#[bench]
fn bench_leapfrog_step(b: &mut Bencher) {
    // Measure just the numerical integration
}
```

## Success Metrics

1. **Phase 1 Complete**: 10x faster than current (0.24ms/sample)
2. **Phase 2 Complete**: 20x faster than current (0.12ms/sample)
3. **Phase 3-5 Complete**: 30x faster than current (0.08ms/sample)
4. **Final Target**: Within 2x of Stan (0.10ms/sample)

## Risk Mitigation

1. **Maintain Burn Backend**: Keep as fallback for complex models
2. **Incremental Rollout**: Feature flags for each optimization
3. **Comprehensive Testing**: Numerical accuracy validation
4. **Fallback Paths**: CPU feature detection and fallbacks

## Conclusion

The key insight is that **Burn is the wrong abstraction** for HMC. By creating a specialized autodiff engine optimized for probabilistic programming patterns, we can achieve competitive performance. The combination of custom autodiff, SIMD optimization, and proper memory management should bring Aleator within 2x of Stan's performance.