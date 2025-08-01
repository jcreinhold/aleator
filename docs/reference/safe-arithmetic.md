# Safe Arithmetic in Aleator

This document explains the safe arithmetic practices used throughout the Aleator codebase to prevent panics from arithmetic overflow/underflow.

## Overview

Rust's default arithmetic operations (`+`, `-`, `*`, `/`, `%`) panic in debug mode when overflow occurs. In a probabilistic programming library used for production inference, unexpected panics are unacceptable. We use safe arithmetic operations throughout to ensure robustness.

## Arithmetic Operations Used

### 1. Saturating Arithmetic

For most operations, we use saturating arithmetic which clamps results to the type's bounds:

```rust
// Addition
let sum = a.saturating_add(b);  // Clamps to MAX if overflow

// Subtraction
let diff = a.saturating_sub(b); // Clamps to 0 if underflow

// Multiplication
let product = a.saturating_mul(b); // Clamps to MAX if overflow
```

**When to use**: Most loop counters, capacity calculations, and index arithmetic where clamping is acceptable.

### 2. Bitshift for Powers of 2

For multiplications by powers of 2, we use left-shift operations which are inherently safe:

```rust
// Instead of: capacity * 2
let doubled = capacity << 1;  // Multiply by 2 via bitshift
```

**When to use**: When multiplying by 2, 4, 8, etc. Common in capacity doublings.

### 3. Wrapping Arithmetic

For hash functions and other modular arithmetic, we use wrapping operations:

```rust
// FNV-1a hash implementation
hash = hash.wrapping_mul(16_777_619);
```

**When to use**: Hash functions, checksums, and other cases where modular arithmetic is desired.

### 4. Checked Arithmetic with Error Handling

For critical operations where overflow indicates a logic error:

```rust
match a.checked_add(b) {
    Some(result) => Ok(result),
    None => Err(Error::ArithmeticOverflow),
}
```

**When to use**: User-facing APIs where overflow should be reported as an error.

## Specific Patterns

### Loop Counters

```rust
// Safe increment
i = i.saturating_add(1);

// For bounded loops, consider using iterators instead
for i in 0..n {
    // No manual increment needed
}
```

### Array/Vector Capacity

```rust
// Safe capacity calculations
let capacity = len.saturating_add(additional);
let double_capacity = capacity << 1;  // Or capacity.saturating_mul(2)
```

### Index Arithmetic

```rust
// Safe bounds calculation
let end = start.saturating_add(chunk_size).min(total_len);

// Safe previous index
let prev_idx = idx.saturating_sub(1);
```

### Duration Arithmetic

```rust
// Safe duration addition
let total = duration1.saturating_add(duration2);
```

## Exceptions

Some arithmetic operations are allowed when:

1. **Compile-time constants**: Operations on constants that can be verified at compile time
2. **Bounded by invariants**: When loop bounds guarantee no overflow (with debug assertions)
3. **Floating-point**: f32/f64 operations don't panic on overflow (they produce infinity)

## Clippy Configuration

The `arithmetic_side_effects` lint is enabled workspace-wide to catch unsafe arithmetic:

```toml
[workspace.lints.clippy]
arithmetic_side_effects = "warn"
```

For specific cases where unsafe arithmetic is intentional and verified safe:

```rust
#[allow(clippy::arithmetic_side_effects)]
i += 1;  // Safe: loop bounds ensure no overflow
```

## Performance Considerations

Safe arithmetic has minimal performance impact:

- Saturating operations compile to efficient CPU instructions
- Bitshifts are often faster than multiplication
- Branch prediction handles overflow checks well
- For hot paths, batch operations to amortize checks

## Migration Guide

When fixing arithmetic warnings:

1. **Default to saturating**: Use `saturating_add/sub/mul` unless you need different behavior
2. **Consider the domain**: Will the values realistically overflow? Choose appropriate method
3. **Document invariants**: If using unsafe arithmetic, document why it's safe
4. **Add tests**: Especially test boundary conditions

## Examples from Aleator

### MCMC Chain Seeding

```rust
// Each chain gets unique seed
let chain_seed = base_seed.saturating_add(chain_id as u64);
```

### SMC Particle Distribution

```rust
// Calculate particles per thread
let chunk_size = n_particles.div_ceil(num_threads);
let start = thread_id.saturating_mul(chunk_size);
let end = start.saturating_add(chunk_size).min(n_particles);
```

### Trace Capacity Estimation

```rust
// Estimate memory needs with buffer
let sites = params.len().saturating_mul(iterations);
let capacity = sites << 1;  // Double for overhead
```

## Conclusion

Safe arithmetic is a small price for robustness. By systematically using saturating, checked, or wrapping operations as appropriate, Aleator ensures that arithmetic operations never cause unexpected panics in production use.
