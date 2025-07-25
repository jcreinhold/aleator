# Aleator Development Lessons Learned

This document captures key insights, patterns, and solutions discovered during development of the Aleator probabilistic programming library in Rust.

## Core Code Quality and Clippy Patterns

### Documentation Requirements

All public functions returning `Result` need explicit error documentation:

```rust
/// Samples from a distribution
///
/// # Errors
/// Returns error if the distribution parameters are invalid
pub fn sample() -> Result<f64, Error> { ... }
```

Functions that might panic should document when:

```rust
/// # Panics
/// Panics when the index is out of bounds
```

### Import and Style Guidelines

**Avoid wildcard imports** - be explicit about what you're using:

```rust
// Bad
use super::*;

// Good
use super::{Distribution, DistributionInfo};
```

**Use `Self` in implementation blocks** instead of repeating the type name:

```rust
// Bad
impl MyType {
    fn new() -> MyType { ... }
}

// Good
impl MyType {
    fn new() -> Self { ... }
}
```

**Prefer `expect()` over `unwrap()`** with descriptive messages:

```rust
// Bad
value.unwrap()

// Good
value.expect("configuration must be valid")
```

### Safe Numeric Conversions

Clippy enforces safer casting patterns:

```rust
// Bad - triggers cast_lossless
let x = i as f64;

// Good - explicit about the conversion safety
let x = f64::from(i);

// For signed to unsigned conversion
let index = u32::try_from(signed_value).expect("index must be positive");
```

**Key insight**: Even when conversions are theoretically safe, explicit methods document intent and catch edge cases.

### Modern Format Strings

Use inline format arguments for cleaner code:

```rust
// Old style
println!("Duration: {:?}", duration);

// Modern style
println!("Duration: {duration:?}");
```

## Generic Type System and Float Migration

### The Challenge of Generic Floats

Moving from hardcoded `f64` to generic float types required systematic changes across the entire codebase. The migration revealed several key patterns:

**Replace hardcoded constants with trait methods**:

```rust
// Before
let zero = 0.0;
let one = 1.0;

// After
let zero = B::Scalar::zero();
let one = B::Scalar::one();
```

**Handle float literal type inference**:

```rust
// In generic context - fails
fn my_model<B: ComputeBackend>(backend: &B) {
    let dist = normal(backend, 0.0, 1.0);  // Error: ambiguous type
}

// Solution: explicit type annotations
fn my_model<B: ComputeBackend>(backend: &B) {
    let dist = normal(backend, 0.0f64, 1.0f64);
}
```

### Incremental Migration Strategy

**Start with foundational types** like traces and transforms before moving to higher-level APIs. Track progress by counting compilation errors after each file.

**Use systematic trait bounds** throughout the codebase:

```rust
where
    B: ComputeBackend,
    B::Scalar: AleatorFloat + From<f64>,
```

**Convert between generic and concrete types** only at boundaries:

```rust
// To f64 for external libraries
let concrete_value = B::Scalar::to_f64(generic_value);

// From f64 for internal use
let generic_value = B::Scalar::from_f64(concrete_value);
```

### Burn Backend Integration

Burn backends are parameterized by float type, requiring careful handling:

```rust
// Use correct backend parameterization
type TestBackend = Autodiff<NdArray<f64>>;  // Not just Autodiff<NdArray>

// Propagate trait bounds through all functions
where B::FloatElem: AleatorFloat
```

**Import patterns**: Burn crates restructured their exports, requiring imports through the main `burn` crate:

```rust
// Correct
use burn::backend::{Autodiff, NdArray};

// Incorrect (causes import errors)
use burn_autodiff::Autodiff;
```

## Performance Optimization Techniques

### Hot Path Optimization

**Inline critical functions** called millions of times in MCMC loops:

```rust
impl<B: ComputeBackend> Distribution<B> for Normal<B> {
    #[inline]
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor { ... }

    #[inline]
    fn log_prob(&self, value: &B::Tensor) -> B::Tensor { ... }
}
```

**Pre-allocate collections** when the size is known:

```rust
// Before
let results: Vec<_> = data.iter().map(|x| process(x)).collect();

// After
let mut results = Vec::with_capacity(data.len());
for item in data {
    results.push(process(item));
}
```

### Caching Distribution Objects

**Problem**: Creating distribution objects on every sample is expensive.

**Solution**: Use `OnceCell` for thread-safe, one-time initialization:

```rust
use once_cell::sync::OnceCell;

pub struct Normal<B: ComputeBackend> {
    cached_dist: OnceCell<RandNormal<f64>>,
    // other fields...
}

impl<B: ComputeBackend> Normal<B> {
    fn get_cached_dist(&self) -> &RandNormal<f64> {
        self.cached_dist.get_or_init(|| {
            RandNormal::<f64>::new(self.mean, self.std)
                .expect("Valid parameters")
        })
    }
}
```

**Why OnceCell over alternatives**:

- `RefCell`: Not thread-safe (fails `Sync` requirement)
- `Mutex`: Locking overhead on every access
- `OnceCell`: Thread-safe, zero overhead after initialization, implements `Clone`

This optimization provided 10-15% speedup in MCMC sampling where distributions are reused millions of times.

## String Address System Optimization

### The Performance Problem

Hierarchical models showed 10-15% overhead due to repeated string allocations in the address system. Every sample/observe call required:

- `format!()` calls creating new strings for indexed parameters
- `join("/")` allocating for hierarchical paths
- HashMap key cloning duplicating strings on insertion
- Thousands of repeated allocations in MCMC iterations

### Hybrid Address Solution

Created a comprehensive address system avoiding string allocations:

```rust
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Address {
    /// Static address known at compile time (zero allocation)
    Static(&'static str),

    /// Dynamically interned address (one-time allocation)
    Interned(InternedId),

    /// Indexed address for loops (no string concatenation)
    Indexed { base: Arc<Address>, index: u32 },

    /// Hierarchical address (recursive structure, no string concat)
    Hierarchical { parent: Arc<Address>, child: Arc<Address> },
}
```

**Key design decisions**:

- **Zero-cost static addresses**: Using `&'static str` for compile-time known addresses
- **String interning**: One-time allocation for dynamic addresses
- **Structural addresses**: Indexed and hierarchical addresses avoid string operations
- **Arc for sharing**: Cheap cloning of complex address structures
- **Display without allocation**: Custom formatting that doesn't create temporary strings

### Ergonomic Address API

Added `IntoAddress` trait for seamless migration:

```rust
// Before
ctx.sample(Address::static("param"), &dist)?;

// After - automatic conversion
ctx.sample("param", &dist)?;
ctx.sample(("weights", i), &dist)?;  // Indexed addresses
```

**Implementation considerations**:

```rust
// Avoid conflicting implementations
impl IntoAddress for &'static str { ... }  // → Static addresses
impl IntoAddress for &String { ... }       // → Dynamic addresses

// Handle common indexing patterns
impl IntoAddress for (&'static str, u32) { ... }  // → Indexed addresses
```

**Performance targets** (expected once migration completes):

- Static addresses: 100% allocation reduction
- Indexed addresses: 95%+ allocation reduction
- Hierarchical models: 80%+ allocation reduction
- Overall MCMC: 10-15% performance improvement

## Advanced Trait Design Patterns

### Python FFI and Lifetime Management

When implementing traits like `IntoAddress` for Python bindings, lifetime issues arise:

**Problem**: Python binding methods receive `&str` with method-scoped lifetimes, but traits expect owned types or static references.

**Solution**: Convert to owned types within Python binding methods:

```rust
// Python interface
pub fn sample(&mut self, name: &str, ...) {
    // Convert to owned type before passing to Rust
    self.ctx.sample(name.to_string(), ...)
}
```

**Key insight**: Python bindings often need lifetime-independent owned types when interfacing with generic Rust APIs.

### Procedural Macro Challenges

When generating code that uses float literals in generic contexts:

```rust
// Generated code fails in generic contexts
pub fn sample<B: ComputeBackend>(backend: &B) -> f64 {
    let dist = normal(backend, 0.0, 1.0); // Error: ambiguous type
}
```

**Solutions**:

1. Add explicit type suffixes: `0.0f64`, `1.0f64`
2. Include necessary trait bounds in generated code
3. Use clippy-friendly patterns (like `AddAssign` instead of manual operators)

### Gradient-Based Sampler Architecture

HMC implementation revealed architectural constraints:

**Type system navigation**:

```rust
// Use correct associated types for different backend traits
where B::FloatElem: AleatorFloat  // For AutodiffBackend
where B::Scalar: AleatorFloat     // For ComputeBackend
```

**Backend compatibility**: Gradient-based samplers require different trait design than traditional MCMC samplers, creating a mismatch between `MCMCSampler` expecting `NativeBackend` and HMC requiring `BurnBackend` for gradients.

## Testing and Documentation Best Practices

### Test Module Patterns

Always import necessary traits in test modules:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::TensorOps; // Required for .as_scalar()
}
```

**Type annotations in tests**: For Burn backends, make tests non-generic when possible:

```rust
type TestBackend = Autodiff<NdArray<f64>>;
```

### Documentation Lints

**Use backticks for code elements**:

```rust
//! Usage: `analyze_profile` <folded_stack_file>
```

**Avoid unnecessary string conversions**:

```rust
// Bad - triggers clippy warning on &&String
func.to_string()

// Good
(*func).to_string()
```

### Profiling Integration

Create multiple output formats for different use cases:

- Visual (SVG flamegraphs) for exploration
- Text reports for CI and documentation
- Structured data (JSON/CSV) for automated analysis

**Key profiling insights discovered**:

- Hierarchical models are 5-10x slower than simple models
- String formatting for addresses was a major bottleneck
- Distribution object creation had 10-15% overhead (fixed with OnceCell)
- Most computation time spent in sampling phase rather than warmup

## Build System and Feature Management

### Feature Flag Isolation

Keep optional dependencies properly isolated:

```rust
#[cfg(feature = "burn-backend")]
use burn::backend::{Autodiff, NdArray};

#[cfg(feature = "burn-backend")]
impl<B: AutodiffBackend> HMC<B> { ... }
```

### Import Path Evolution

External crates may restructure exports between versions. Always verify import paths and prefer importing through main crate modules when available.

### Error Handling Evolution

Error enums evolve during development:

- `InferenceError::InvalidConfiguration` → `InferenceError::Configuration`
- `InferenceError::ComputationFailed` → `InferenceError::Algorithm`

Keep error handling flexible and update systematically across the codebase.

---

## Key Architectural Insights

1. **Incremental migration beats big-bang rewrites** - update type systems one component at a time
2. **Performance optimization requires profiling first** - measure before optimizing
3. **Zero-cost abstractions are possible** - with careful enum and trait design
4. **String allocation is often the bottleneck** - address systems and interning provide major wins
5. **Generic type systems cascade changes** - expect updates to propagate through many files
6. **Thread safety constraints shape API design** - `Send + Sync` requirements affect caching strategies
7. **Feature flags must be comprehensive** - all optional functionality behind feature gates
8. **Documentation as code** - comprehensive error documentation prevents user confusion
