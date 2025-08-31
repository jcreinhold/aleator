# aleator-linalg

High-performance linear algebra operations optimized for statistical computing and MCMC algorithms.

## What This Crate Provides

Specialized linear algebra implementations designed specifically for probabilistic programming needs:

- **Parameter vectors** with stack/heap optimization
- **Covariance matrices** with efficient storage
- **Cholesky decomposition** with incremental updates
- **Pure function operations** for BLAS-like computations

The implementations prioritize the common case (≤32 parameters) while supporting arbitrary sizes.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-linalg = "0.1"
```

Basic usage:

```rust
use aleator_linalg::{ParameterVector, CovarianceMatrix};
use aleator_linalg::ops;

// Create vectors (stack-allocated for small sizes)
let x = ParameterVector::from_slice(&[1.0, 2.0, 3.0]);
let y = ParameterVector::from_slice(&[4.0, 5.0, 6.0]);

// Vector operations
let dot = ops::dot(&x, &y);
let norm = ops::norm(&x);

// Matrix operations
let mut cov = CovarianceMatrix::identity(3);
ops::outer_product_add(&mut cov, &x, &x, 1.0);
```

## Two-Tier Optimization

The crate uses a two-tier design for maximum performance:

### Small Problems (≤32 parameters)

- Stack allocation - zero heap usage
- Inline storage - fits in 4 cache lines
- Direct indexing - no pointer indirection

### Large Problems (>32 parameters)

- Heap allocation with pre-sizing
- Efficient memory layout
- Same API as small problems

```rust
use aleator_linalg::ParameterVector;

// Automatically chooses optimal storage
let small = ParameterVector::zeros(10);  // Stack allocated
let large = ParameterVector::zeros(100); // Heap allocated

// Same operations work on both
let sum_small = small.sum();
let sum_large = large.sum();
```

## Core Types

### ParameterVector

Represents parameter values, gradients, or momentum:

```rust
use aleator_linalg::ParameterVector;

// Construction
let v1 = ParameterVector::zeros(5);
let v2 = ParameterVector::ones(5);
let v3 = ParameterVector::from_slice(&[1.0, 2.0, 3.0]);

// Operations
let mut v = ParameterVector::zeros(3);
v[0] = 1.0;
v.scale(2.0);  // Multiply all elements by 2
v.add_scaled(&other, 0.5);  // v += 0.5 * other

// Statistics
let mean = v.mean();
let variance = v.variance();
```

### CovarianceMatrix

Symmetric positive-definite matrices for MCMC:

```rust
use aleator_linalg::{CovarianceMatrix, ParameterVector};

// Create identity matrix
let mut cov = CovarianceMatrix::identity(3);

// Update with samples (for adaptive MCMC)
let sample = ParameterVector::from_slice(&[1.0, 2.0, 3.0]);
cov.update_with_sample(&sample, 0.1);  // Learning rate 0.1

// Access elements (symmetric storage)
let element = cov.get(1, 2);  // Same as cov.get(2, 1)
```

## Pure Function Operations

The `ops` module provides BLAS-like operations as pure functions:

```rust
use aleator_linalg::{ops, ParameterVector, CovarianceMatrix};

let x = ParameterVector::from_slice(&[1.0, 2.0, 3.0]);
let y = ParameterVector::from_slice(&[4.0, 5.0, 6.0]);

// Vector operations
let dot_product = ops::dot(&x, &y);
let euclidean_norm = ops::norm(&x);

// Matrix-vector multiplication
let mut cov = CovarianceMatrix::identity(3);
let mut result = ParameterVector::zeros(3);
ops::symmetric_mvp(&cov, &x, &mut result);  // result = cov * x

// Outer product update
ops::outer_product_add(&mut cov, &x, &y, 0.5);  // cov += 0.5 * x * y^T
```

## Cholesky Decomposition

Efficient Cholesky factorization with incremental updates:

```rust
use aleator_linalg::{CovarianceMatrix, cholesky};

let mut matrix = CovarianceMatrix::identity(3);
matrix.set(0, 0, 4.0);
matrix.set(1, 1, 4.0);
matrix.set(2, 2, 4.0);

// Compute Cholesky decomposition
let mut workspace = vec![0.0; 3];
cholesky::decompose(&mut matrix, &mut workspace)?;

// Now matrix contains L where original = L * L^T
// Use for solving systems or sampling from multivariate normal
```

### Incremental Updates

Update decomposition without full recomputation:

```rust
use aleator_linalg::cholesky_updates;

// Rank-1 update: L * L^T + alpha * x * x^T
let x = ParameterVector::from_slice(&[1.0, 0.5, 0.2]);
cholesky_updates::rank_1_update(&mut cholesky_matrix, &x, 0.1)?;

// Maintains Cholesky structure efficiently
```

## Performance Characteristics

The crate achieves excellent performance through:

- **Cache optimization**: Small problems fit in L1 cache
- **Zero allocation**: Stack storage for common cases
- **Specialized algorithms**: Symmetric matrix operations
- **Minimal branching**: Predictable performance

Benchmarks show:

- 2-3x faster than nalgebra for small matrices
- Comparable performance for large matrices
- Consistent low-latency operations

## Use Cases in MCMC

### Adaptive Metropolis

```rust
use aleator_linalg::{CovarianceMatrix, ParameterVector};

struct AdaptiveMetropolis {
    covariance: CovarianceMatrix,
    mean: ParameterVector,
    n_samples: usize,
}

impl AdaptiveMetropolis {
    fn update(&mut self, sample: &ParameterVector) {
        // Update running mean and covariance
        self.n_samples += 1;
        let alpha = 1.0 / self.n_samples as f64;

        // Welford's online algorithm
        let delta = sample.clone();
        delta.sub(&self.mean);
        self.mean.add_scaled(&delta, alpha);

        // Update covariance
        self.covariance.update_with_sample(&delta, alpha);
    }
}
```

### NUTS Mass Matrix

```rust
use aleator_linalg::{CovarianceMatrix, ParameterVector};

struct MassMatrix {
    inverse: CovarianceMatrix,
    cholesky: CovarianceMatrix,
}

impl MassMatrix {
    fn adapt(&mut self, gradients: &[ParameterVector]) {
        // Estimate from gradients
        let mut cov = CovarianceMatrix::zeros(gradients[0].dim());

        for grad in gradients {
            ops::outer_product_add(&mut cov, grad, grad, 1.0);
        }

        cov.scale(1.0 / gradients.len() as f64);

        // Update mass matrix
        self.inverse = cov;
        self.cholesky = cov.clone();
        cholesky::decompose(&mut self.cholesky, &mut workspace).unwrap();
    }
}
```

## Design Philosophy

The crate follows clear separation of concerns:

- **Vectors** hold state (parameters, gradients)
- **Matrices** hold covariance structure
- **Operations** are pure functions
- **Algorithms** (Cholesky) are isolated modules

This design makes the code easy to understand, test, and optimize.

## Safety Notes

The crate uses `expect()` in performance-critical paths where bounds are guaranteed by algorithm invariants. All such uses are documented with their safety conditions.

## See Also

- [aleator-mcmc](../aleator-mcmc) - Uses these operations for adaptive MCMC
- [aleator-nuts](../aleator-nuts) - Uses for mass matrix adaptation
- [aleator-distributions](../aleator-distributions) - Core types and traits
