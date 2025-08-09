# Essential Clippy Warnings for Aleator

## Critical Issues (Always Fix)

### 1. Undocumented Errors and Panics

```rust
// BAD - Missing documentation
pub fn sample() -> Result<f64, Error> { ... }

// GOOD - Document error conditions
/// # Errors
/// Returns error if distribution parameters are invalid
pub fn sample() -> Result<f64, Error> { ... }
```

### 2. Unsafe Memory Operations

```rust
// BAD - Undocumented unsafe
unsafe { *ptr = value; }

// GOOD - Document safety invariants
/// SAFETY: Caller ensures ptr is valid and aligned
unsafe { *ptr = value; }
```

### 3. Wildcard Imports

```rust
// BAD
use super::*;

// GOOD
use super::{Distribution, DistributionInfo};
```

### 4. Lossy Numeric Conversions

```rust
// BAD
let x = i as f64;

// GOOD
let x = f64::from(i);
```

## Safe to Ignore (With Explicit Annotation)

### 1. Verified Safe Arithmetic

```rust
// OK with justification
#[allow(clippy::arithmetic_side_effects)] // Loop bounds ensure no overflow
for i in 0..verified_max {
    counter += 1;
}
```

### 2. Bounds-Checked Indexing

```rust
// OK when bounds are verified elsewhere
#[allow(clippy::indexing_slicing)] // Length checked above
let item = vec[index];
```

### 3. Controlled Panics in Tests/Debug

```rust
// OK in tests and debug builds
#[cfg(test)]
let value = result.unwrap(); // Test data is always valid

#[cfg(debug_assertions)]
let value = result.expect("Debug assertion failed");
```

## Recommended Upgrades

### 1. Modern Error Handling

```rust
// Upgrade: expect() over unwrap()
value.expect("config must be valid")

// Upgrade: ? operator over match
let content = fs::read_to_string(path)?;
```

### 2. Format String Modernization

```rust
// OLD
println!("Value: {}", value);

// NEW
println!("Value: {value}");
```

### 3. Self in Implementations

```rust
// OLD
impl MyType {
    fn new() -> MyType { ... }
}

// NEW
impl MyType {
    fn new() -> Self { ... }
}
```

## Key Principle

**Fix what's dangerous, annotate what's safe.** Focus effort on actual safety issues rather than pedantic style preferences. When operations are mathematically or logically guaranteed safe, use `#[allow(clippy::warning_name)]` with a brief justification.
