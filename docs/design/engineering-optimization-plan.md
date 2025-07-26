# Engineering Optimization Plan for Aleator

## Executive Summary

This document outlines the strategic migration of Aleator from a tensor-first probabilistic programming library to a scalar-first, high-performance library optimized for software engineering use cases. The core insight: **99% of software engineering probabilistic problems work with scalar values, not tensors**.

## Current State Analysis

### Performance Reality

- MetropolisHastings (Native): **0.01ms per sample**
- HMC (Burn): **2.4ms per sample** (240x slower)
- Every `.sample()` call is followed by `.as_scalar()`
- Tensor abstraction adds 10-100x overhead for scalar operations

### Usage Patterns

```rust
// Current (verbose, slow):
let bias = ctx.sample("bias", &beta(ctx.backend(), 2.0, 5.0))?;
let bias_value = bias.as_scalar();  // Always converting!

// Desired (direct, fast):
let bias: f64 = ctx.sample("bias", &beta(2.0, 5.0))?;
```

## Target Audience & Use Cases

### Primary: Software Engineers (95%)

Real-world applications that need probabilistic reasoning:

1. **Intelligent Retry Logic**
   - Model transient vs permanent failures
   - Adaptive backoff strategies
   - Circuit breaker decisions

2. **Probabilistic Load Balancing**
   - Route requests based on uncertain server health
   - Predict response times under load
   - Dynamic capacity planning

3. **Race Condition Detection**
   - Model timing-dependent bugs
   - Predict deadlock probability
   - Optimize lock acquisition order

4. **Smart Rate Limiting**
   - Distinguish legitimate spikes from abuse
   - User behavior modeling
   - Adaptive threshold setting

5. **Query Optimization**
   - Handle uncertain cardinality estimates
   - Cache hit probability modeling
   - Index selection under uncertainty

### Secondary: ML Researchers (5%)

- Already served by PyTorch, JAX, Stan
- Need tensor operations and autodiff
- Willing to accept complexity for power

## Migration Strategy

### Phase 1: Core Simplification (Weeks 1-2)

#### 1.1 Create Native-First API

```rust
// New simple API in aleator-core
pub mod aleator {
    // Direct types, no generics
    pub struct Normal { mean: f64, std: f64 }
    pub struct Beta { alpha: f64, beta: f64 }

    impl Normal {
        pub fn new(mean: f64, std: f64) -> Self { ... }
        pub fn sample(&self, rng: &mut Rng) -> f64 { ... }
        pub fn log_prob(&self, x: f64) -> f64 { ... }
    }
}
```

#### 1.2 Simplify Context

```rust
pub struct Context {
    trace: Trace,
    rng: fastrand::Rng,
}

impl Context {
    // Direct scalar sampling
    pub fn sample(&mut self, addr: &str, dist: &impl Distribution) -> f64;

    // Array sampling when needed
    pub fn sample_array(&mut self, addr: &str, dist: &impl ArrayDistribution) -> Vec<f64>;
}
```

#### 1.3 Remove Backend from Distribution Factory Functions

```rust
// Before:
let dist = normal(&backend, 0.0, 1.0);

// After:
let dist = normal(0.0, 1.0);
```

### Phase 2: Extract Tensor Support (Weeks 3-4)

#### 2.1 Create `aleator-tensor` Crate

Structure:

```
aleator-tensor/
├── src/
│   ├── backend/        # ComputeBackend trait
│   ├── burn/           # Burn integration
│   ├── distributions/  # Tensor-based distributions
│   └── context.rs      # TensorContext
```

#### 2.2 Move HMC to `aleator-tensor`

- HMC requires gradients, belongs with tensor support
- Keep simple MCMC (MH, slice sampling) in core
- Document migration path for users

#### 2.3 Create Migration Shim

```rust
// Temporary compatibility layer
pub mod aleator::compat {
    pub type NativeBackend = ();  // Dummy type

    pub fn normal(_backend: &(), mean: f64, std: f64) -> Normal {
        Normal::new(mean, std)
    }
}
```

### Phase 3: Performance Optimization (Weeks 5-6)

#### 3.1 Scalar-Optimized SimpleTensor

```rust
pub enum Value {
    Scalar(f64),        // Stack allocated, Copy
    Array(Box<[f64]>),  // Heap allocated when needed
}

impl Value {
    #[inline(always)]
    pub fn as_scalar(&self) -> f64 {
        match self {
            Value::Scalar(x) => *x,  // Zero cost
            Value::Array(_) => panic!("Expected scalar"),
        }
    }
}
```

#### 3.2 Inline Critical Paths

- Mark all scalar operations `#[inline(always)]`
- Use const generics for small arrays
- Eliminate virtual dispatch in hot paths

#### 3.3 Cache-Friendly Trace Structure

```rust
// Current: HashMap with scattered memory access
// New: Arena-allocated contiguous storage
pub struct Trace {
    sites: Vec<SampleSite>,
    index: FxHashMap<Address, usize>,  // Fast hash
}
```

### Phase 4: Native Autodiff (Future)

#### 4.1 Dual Number Implementation

```rust
#[derive(Copy, Clone)]
pub struct Dual {
    value: f64,
    grad: f64,
}

// Efficient forward-mode AD for small models
impl Add for Dual {
    fn add(self, other: Self) -> Self {
        Dual {
            value: self.value + other.value,
            grad: self.grad + other.grad,
        }
    }
}
```

#### 4.2 Reverse-Mode AD for HMC

- Tape-based implementation
- Zero allocation for scalar operations
- 10x faster than Burn for small models

## API Design Principles

### 1. Zero-Cost Abstractions

```rust
// Bad: Generic overhead
fn sample<B: Backend>(backend: &B, dist: &Distribution<B>) -> B::Tensor

// Good: Direct types
fn sample(dist: &Normal) -> f64
```

### 2. Progressive Disclosure

```rust
// Level 1: Simple sampling
let x = normal(0.0, 1.0).sample(&mut rng);

// Level 2: Probabilistic programs
let mut ctx = Context::new();
let x = ctx.sample("x", &normal(0.0, 1.0));

// Level 3: Advanced inference (opt-in)
use aleator::inference::nuts;
let samples = nuts(&model, 1000);
```

### 3. Fail Fast, Clear Errors

```rust
// Instead of generic trait bounds errors:
// "the trait bound `T: ComputeBackend` is not satisfied"

// Clear domain errors:
// "Standard deviation must be positive, got -1.0"
```

## Implementation Priorities

### Must Have (v0.1)

- [ ] Simple scalar API
- [ ] Fast MH sampling
- [ ] Core distributions (Normal, Beta, Bernoulli)
- [ ] Basic inference (forward, MH)

### Should Have (v0.2)

- [ ] Array distributions (Dirichlet, Multinomial)
- [ ] Advanced samplers (Slice, Gibbs)
- [ ] Performance benchmarks
- [ ] Integration examples

### Nice to Have (v0.3+)

- [ ] Native autodiff
- [ ] GPU support
- [ ] Distributed inference
- [ ] Streaming inference

## Success Metrics

### Performance

- Scalar sampling: < 10ns overhead
- MH iteration: < 100ns for simple models
- Memory: Zero allocations in hot paths

### Usability

- Time to first sample: < 5 minutes
- Lines of code for coin flip: < 10
- Type errors: Zero generic noise

### Adoption

- GitHub stars: 1000+ in first year
- Production users: 10+ companies
- Community contributions: 50+ PRs

## Migration Timeline

1. **Week 1-2**: Core API redesign
2. **Week 3-4**: Extract tensor support
3. **Week 5-6**: Performance optimization
4. **Week 7-8**: Documentation & examples
5. **Week 9-10**: Beta release & feedback
6. **Week 11-12**: v0.1 release

## Risks & Mitigations

### Risk: Breaking existing users

**Mitigation**: Compatibility shim, clear migration guide

### Risk: Losing ML audience

**Mitigation**: aleator-tensor provides full functionality

### Risk: Performance regression

**Mitigation**: Comprehensive benchmarks, CI performance tests

## Conclusion

By focusing on software engineering use cases and removing unnecessary tensor abstractions, Aleator can become the go-to probabilistic programming library for production systems. The key insight: **Make simple things simple, complex things possible**.
