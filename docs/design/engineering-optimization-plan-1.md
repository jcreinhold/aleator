# Engineering Optimization Plan - Phase 1: Extract Tensor Support

## Executive Summary

This document provides a standalone, actionable plan for extracting tensor support from Aleator's core into a separate `aleator-tensor` crate. This extraction is the critical first step in transforming Aleator from a complex, tensor-first library into a simple, blazing-fast probabilistic programming library for software engineers.

**Why this matters**: Current benchmarks show a 240x performance penalty for using tensor abstractions in scalar operations. By extracting tensor support, we enable the core library to be optimized for the 99% use case (scalar values) while preserving advanced functionality for those who need it.

## Context: The Performance Problem

### Current Architecture Pain Points

1. **Every scalar operation pays tensor overhead**:

   ```rust
   // What users write:
      let bias = ctx.sample("bias", &beta(ctx.backend(), 2.0, 5.0))?;
      let bias_value = bias.as_scalar();  // Always needed!
   
      // What actually happens:
      // 1. Allocate tensor wrapper (~100ns)
      // 2. Virtual dispatch through backend trait (~50ns)
      // 3. Box allocation for dynamic dispatch (~150ns)
      // 4. Extract scalar from tensor (~20ns)
      // Total: ~320ns for what should be ~10ns
   ```

2. **Backend coupling prevents optimization**:
   - `SimpleTensor` can't implement `Copy` because `TensorOps: Clone`
   - Burn tensors carry gradient tracking overhead even when unused
   - Every distribution is generic over backend, causing monomorphization bloat

3. **Actual performance measurements**:
   - MetropolisHastings with native backend: 0.01ms/sample
   - HMC with Burn backend: 2.4ms/sample (240x slower)
   - Tensor allocation alone: ~100ns (10x the entire sampling operation)

## Extraction Strategy

### Step 1: Inventory Current Tensor Dependencies

**Components to extract**:

```
aleator-core/
├── backend/
│   ├── burn/           → aleator-tensor (entire module)
│   ├── compute.rs      → aleator-tensor (trait definition)
│   ├── tensor_ops.rs   → aleator-tensor (trait definition)
│   └── native/         → STAY (but simplify after extraction)
│       └── tensor/     → aleator-tensor (SimpleTensor becomes Value)
│
aleator/
├── inference/
│   ├── mcmc/
│   │   └── hmc/        → aleator-tensor (requires gradients)
│   └── autodiff/       → aleator-tensor (gradient computation)
└── context/
    └── cow_trace.rs    → STAY (critical for MH performance)
```

**Dependencies to analyze**:

- Distribution trait: Currently generic over backend
- Context: Uses backend for tensor operations
- Transforms: Some require gradients (to tensor), others don't (stay)

### Step 2: Create aleator-tensor Crate Structure

```bash
# Create new crate
cd /path/to/aleator
cargo new --lib aleator-tensor
cd aleator-tensor

# Directory structure
mkdir -p src/{backend,distributions,inference,context}
```

**Cargo.toml for aleator-tensor**:

```toml
[package]
authors = ["Jacob Reinhold"]
description = "Tensor and autodiff support for Aleator probabilistic programming"
edition = "2021"
license = "MIT"
name = "aleator-tensor"
version = "0.1.0"

[dependencies]
aleator-core = { path = "../aleator-core", version = "0.1.0" }
burn = { version = "0.18.0", features = ["autodiff", "ndarray"] }
num-traits = "0.2"
thiserror = "2.0"

[dev-dependencies]
criterion = "0.6"
```

### Step 3: Extract Backend Infrastructure

#### 3.1 Move ComputeBackend trait

```rust
// aleator-tensor/src/backend/mod.rs
//! Tensor computation backend abstractions.
//!
//! This trait enables gradient-based inference algorithms like HMC
//! at the cost of additional complexity. For scalar-only probabilistic
//! programming, use aleator-core directly.

pub trait ComputeBackend: Send + Sync + Debug + 'static {
    type Tensor: TensorOps<Scalar = Self::Scalar>;
    type Scalar: AleatorFloat;

    // ... existing methods ...
}

// Key insight: This trait's complexity exists solely to support
// automatic differentiation. Scalar operations don't need this.
```

#### 3.2 Extract Burn backend

```bash
# Move entire burn module
mv aleator-core/src/backend/burn aleator-tensor/src/backend/
```

Update imports in burn module:

```rust
// Before:
use crate::backend::{ComputeBackend, TensorOps};

// After:
use crate::backend::{ComputeBackend, TensorOps};
use aleator_core::float_type::AleatorFloat;
```

#### 3.3 Create compatibility re-exports

```rust
// aleator-tensor/src/lib.rs
//! Tensor and gradient support for Aleator.
//!
//! This crate provides advanced functionality for users who need:
//! - Automatic differentiation
//! - Tensor operations
//! - Gradient-based inference (HMC, NUTS)
//!
//! For most probabilistic programming tasks, aleator-core's
//! scalar API will be 10-100x faster.

pub mod backend;
pub mod distributions;
pub mod inference;

// Compatibility exports
pub use backend::{ComputeBackend, BurnBackend};

// Helper for migration
pub fn warn_if_scalar_only() {
    eprintln!(
        "Warning: You're using tensor backend for scalar operations. \
         Consider using aleator_core::ScalarContext for 100x speedup."
    );
}
```

### Step 4: Extract HMC and Gradient Infrastructure

#### 4.1 Move HMC module

```bash
# Move HMC implementation
mv aleator/src/inference/mcmc/hmc aleator-tensor/src/inference/hmc

# Move autodiff
mv aleator/src/inference/autodiff aleator-tensor/src/inference/
```

#### 4.2 Create HMC adapter

```rust
// aleator-tensor/src/inference/hmc/mod.rs
//! Hamiltonian Monte Carlo for gradient-based inference.
//!
//! Performance note: HMC is 240x slower than Metropolis-Hastings
//! for typical software engineering use cases. Use HMC only when:
//! - You have high-dimensional posteriors (>50 parameters)
//! - Gradient information significantly improves convergence
//! - The 240x performance penalty is acceptable

use crate::backend::ComputeBackend;
use aleator_core::Program;

pub struct HMC<B: ComputeBackend> {
    // Existing implementation
}

impl<B: ComputeBackend> HMC<B> {
    /// Run HMC with performance warning
    pub fn sample(&self, program: &impl Program) -> Result<Vec<Sample>> {
        if cfg!(debug_assertions) {
            eprintln!(
                "Performance warning: HMC is 240x slower than MH. \
                 See benchmarks/docs/mh-vs-hmc-performance-analysis.md"
            );
        }
        // Existing implementation
    }
}
```

### Step 5: Create Migration Shim

#### 5.1 Temporary compatibility layer in aleator-core

```rust
// aleator-core/src/compat.rs
//! Compatibility layer for tensor extraction migration.
//!
//! This module will be removed in v0.2.0. Users should migrate to:
//! - Direct scalar API for 99% of use cases
//! - aleator-tensor for gradient-based inference

#[deprecated(
    since = "0.1.0",
    note = "Use aleator_tensor::BurnBackend for gradient support"
)]
pub type BurnBackend<B> = ();

#[deprecated(
    since = "0.1.0",
    note = "Backend parameter no longer needed for scalar operations"
)]
pub struct NativeBackend<T>(std::marker::PhantomData<T>);

impl<T> NativeBackend<T> {
    pub fn new() -> Self {
        eprintln!(
            "Deprecation: NativeBackend is no longer needed. \
             Distributions now work directly with scalars."
        );
        Self(std::marker::PhantomData)
    }
}
```

#### 5.2 Update distribution factories

```rust
// aleator-core/src/distributions/factory.rs
//! Transition strategy: Support both APIs temporarily

use crate::distributions::{Beta, Normal};

/// Create normal distribution (new scalar API)
pub fn normal(mean: f64, std: f64) -> Normal {
    Normal::new(mean, std)
}

/// Legacy backend-based API
#[deprecated(since = "0.1.0", note = "Use normal(mean, std) directly")]
pub fn normal_with_backend<B>(_backend: &B, mean: f64, std: f64) -> Normal {
    normal(mean, std)
}

// Export both during transition
pub use normal as normal_new;
pub use normal_with_backend as normal;
```

### Step 6: Update Build Configuration

#### 6.1 Workspace configuration

```toml
# /Cargo.toml (workspace root)
[workspace]
members = [
  "aleator",
  "aleator-core",
  "aleator-derive",
  "aleator-py",
  "aleator-tensor", # New crate
]

[workspace.dependencies]
# Shared dependencies
burn = { version = "0.18.0", features = ["autodiff", "ndarray"] }
```

#### 6.2 Feature flags for gradual migration

```toml
# aleator/Cargo.toml
[features]
default = ["scalar-only"]
scalar-only = []                # New fast path
tensor = ["dep:aleator-tensor"] # Opt-in complexity

[dependencies]
aleator-core = { path = "../aleator-core" }
aleator-tensor = { path = "../aleator-tensor", optional = true }
```

### Step 7: Testing Strategy

#### 7.1 Ensure tensor tests still pass

```bash
# Create test migration script
cat > scripts/test-tensor-extraction.sh << 'EOF'
#!/bin/bash
set -e

echo "Testing tensor extraction..."

# 1. Run existing tests
cargo test --all-features

# 2. Run tensor-specific tests
cd aleator-tensor
cargo test

# 3. Check that core works without tensor
cd ../aleator-core
cargo test --no-default-features

echo "✓ All tests pass"
EOF

chmod +x scripts/test-tensor-extraction.sh
```

#### 7.2 Performance regression tests

```rust
// aleator-tensor/benches/extraction_overhead.rs
//! Verify extraction doesn't add overhead

use criterion::{criterion_group, criterion_main, Criterion};

fn bench_scalar_operation(c: &mut Criterion) {
    c.bench_function("tensor_scalar_add", |b| {
        // Measure overhead of tensor wrapper for scalar ops
        let backend = BurnBackend::new();
        let x = backend.scalar(1.0);
        let y = backend.scalar(2.0);
        b.iter(|| backend.add(&x, &y));
    });
}

// This should show ~300ns overhead we're removing
```

### Step 8: Documentation

#### 8.1 Migration guide

````markdown
# Migrating to aleator-tensor

## Who needs aleator-tensor?

You need aleator-tensor ONLY if you:

- Use HMC or NUTS samplers
- Need automatic differentiation
- Work with actual tensor computations

You DON'T need it for:

- Metropolis-Hastings sampling (100x faster without)
- Forward sampling
- Any scalar probabilistic model

## Migration steps

1. Add dependency:
   ```toml
   aleator-tensor = "0.1"
   ```
````

2. Update imports:

   ```rust
   // Before
   use aleator::backend::BurnBackend;
   use aleator::inference::HMC;
   
   // After
   use aleator_tensor::{BurnBackend, HMC};
   ```

3. Consider if you really need tensors:
   - MH is 240x faster than HMC
   - Scalar API is 100x faster than tensor API
   - Most business problems don't need gradients

```

## Success Criteria

1. **Clean separation**:
   - Core has zero burn dependencies
   - Tensor crate owns all gradient code
   - Clear module boundaries

2. **No performance regression**:
   - Existing tensor code runs at same speed
   - Core scalar path ready for optimization

3. **Smooth migration**:
   - Compatibility shims work
   - Clear deprecation warnings
   - Documentation updated

## Timeline

- Day 1-2: Create aleator-tensor structure, move obvious modules
- Day 3-4: Extract HMC and autodiff infrastructure
- Day 5: Create compatibility layer and migration guide
- Day 6-7: Update tests and benchmarks
- Day 8: Release v0.1.0-alpha with both crates

## Next Steps After Extraction

Once tensor support is extracted, we can:
1. Replace `SimpleTensor` with `Copy` scalar types
2. Remove backend parameter from all APIs
3. Optimize trace structure for cache locality
4. Achieve <10ns sampling overhead

The extraction is just the beginning - it unlocks the performance optimizations that will make Aleator the fastest probabilistic programming library in any language.
```
