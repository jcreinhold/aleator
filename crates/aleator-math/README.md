# aleator-math

Mathematical operations beyond the standard library for probabilistic programming.

## What This Crate Provides

This crate fills gaps in Rust's standard library with special functions, linear algebra types, fast approximations, and automatic differentiation support. It follows a "no trivial wrappers" philosophy - use `x.exp()` from std, not `aleator_math::exp(x)`.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-math = "0.1"

# Optional: Enable SIMD optimizations
aleator-math = { version = "0.1", features = ["simd"] }
```

Use mathematical functions:

```rust
use aleator_math::{sigmoid, gamma, log_beta, digamma};
use aleator_math::{ParameterVector, CovarianceMatrix};

// Special functions
let s = sigmoid(2.5);
let g = gamma(3.0);
let lb = log_beta(2.0, 3.0);
let d = digamma(1.5);

// Linear algebra
let mut params = ParameterVector::zeros(10);
params[0] = 1.0;

let mut cov = CovarianceMatrix::identity(10);
cov.scale(2.0);
```

## Mathematical Functions

### Standard Extensions

Functions missing from std:

```rust
// Sigmoid activation
let y = sigmoid(x);  // 1 / (1 + exp(-x))

// Stable log-sum-exp
let result = log_sum_exp(&[1.0, 2.0, 3.0]);
```

### Special Functions

Statistical special functions with high accuracy:

```rust
// Gamma function and friends
let g = gamma(x);           // Γ(x)
let lg = log_gamma(x);      // ln Γ(x)
let dg = digamma(x);        // ψ(x) = d/dx ln Γ(x)
let tg = trigamma(x);       // ψ'(x)

// Beta function
let b = beta(a, b);         // B(a,b)
let lb = log_beta(a, b);    // ln B(a,b)
```

### Fast Approximations

Trade accuracy for speed:

```rust
use aleator_math::fast;

// ~2x faster, accurate to 1e-3
let quick = fast::digamma(x);
let approx = fast::log_gamma(x);
```

## Linear Algebra Types

### ParameterVector

Efficient parameter storage with inline optimization:

```rust
use aleator_math::ParameterVector;

// Small vectors stored inline (no allocation)
let mut small = ParameterVector::zeros(10);

// Large vectors heap-allocated
let mut large = ParameterVector::from_vec(vec![0.0; 1000]);

// Common operations
let dot = small.dot(&other);
let norm = small.norm();
small.scale(2.0);
small.add_scaled(&other, 0.5);
```

### CovarianceMatrix

Specialized for MCMC covariance adaptation:

```rust
use aleator_math::CovarianceMatrix;

// Identity matrix
let mut cov = CovarianceMatrix::identity(dim);

// Diagonal matrix
let mut diag = CovarianceMatrix::diagonal(&variances);

// Cholesky decomposition built-in
let chol = cov.cholesky_factor()?;
cov.apply_cholesky(&input, &mut output)?;

// Efficient updates
cov.scale(1.1);  // Global scaling
```

The type automatically switches between packed (triangular) and full storage based on size, optimizing memory usage for symmetric matrices.

## Automatic Differentiation Support

Transforms with Jacobian tracking:

```rust
use aleator_math::autodiff::{Transform, TransformResult};

// Logit transform with automatic Jacobian
let result = Transform::logit(p);
assert_eq!(result.value, p.ln() - (1.0 - p).ln());
assert_eq!(result.log_jacobian, -(p.ln() + (1.0 - p).ln()));

// Compose transforms
let x = Transform::log(value);
let y = Transform::scale(x.value, 2.0);
let total_jacobian = x.log_jacobian + y.log_jacobian;
```

These transforms integrate with aleator-autodiff for gradient-based samplers like NUTS.

## Performance Module

Low-level APIs for algorithm implementations:

```rust
use aleator_math::perf::{Workspace, packed_index};

// Thread-local workspace for allocation-free operations
let mut workspace = Workspace::acquire(dim);

// Work with packed matrix storage
let idx = packed_index(i, j);  // Convert (i,j) to packed index
```

⚠️ **Warning**: The `perf` module trades safety for speed. Only use if you've profiled and found a bottleneck.

## SIMD Optimizations

Enable with the `simd` feature:

```toml
aleator-math = { version = "0.1", features = ["simd"] }
```

When enabled, vector operations automatically use platform SIMD:

```rust
// These operations use SIMD when available
let dot = v1.dot(&v2);        // AVX/NEON dot product
v1.add_scaled(&v2, 0.5);      // Vectorized axpy
let norm = v1.norm();          // SIMD sum of squares
```

The API remains unchanged - SIMD is an implementation detail.

## Design Philosophy

### No Trivial Wrappers

If std has it, use std:

```rust
// YES: Use standard library directly
let y = x.exp();
let z = x.ln();

// NO: Don't wrap std functions
// let y = aleator_math::exp(x);
```

### Deep Modules

Simple interfaces hiding complexity:

```rust
// Simple API
let g = gamma(3.5);

// Hides: Lanczos approximation, reflection formula,
// special cases, overflow handling
```

### Clear Purpose

Module names communicate intent:

- `special` - Statistical special functions
- `autodiff` - Jacobian-aware transforms
- `perf` - Performance-critical unsafe APIs
- `fast` - Speed/accuracy tradeoff approximations

## Numerical Stability

All implementations prioritize correctness:

```rust
// Log-gamma avoids overflow
let lg = log_gamma(200.0);  // Would overflow as gamma(200)

// Sigmoid avoids exp overflow
let s = sigmoid(-100.0);     // Stable computation

// Matrix operations check conditioning
let result = cov.solve(&b)?; // Returns error if singular
```

## Common Usage Patterns

### In Distribution Implementations

```rust
use aleator_math::{log_gamma, log_beta};

impl Beta {
    fn log_prob(&self, x: f64) -> f64 {
        let norm = log_beta(self.alpha, self.beta);
        (self.alpha - 1.0) * x.ln()
            + (self.beta - 1.0) * (1.0 - x).ln()
            - norm
    }
}
```

### In MCMC Algorithms

```rust
use aleator_math::CovarianceMatrix;

// Adaptive covariance
let mut proposal_cov = CovarianceMatrix::identity(dim);

for iteration in 0..n_iterations {
    // Sample from multivariate normal
    proposal_cov.apply_cholesky(&z, &mut proposal)?;

    // Adapt covariance
    if iteration % 100 == 0 {
        proposal_cov.scale(adaptation_factor);
    }
}
```

## See Also

- [aleator-distributions](../aleator-distributions) - Uses special functions
- [aleator-autodiff](../aleator-autodiff) - Automatic differentiation
- [aleator-mcmc](../aleator-mcmc) - Uses linear algebra types
