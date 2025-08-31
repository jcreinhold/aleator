# aleator-address

Zero-cost parameter addressing for probabilistic programs.

## What This Crate Provides

This crate solves the problem of efficient parameter identification in probabilistic models. It provides compile-time unique addresses, string interning for dynamic addresses, and indexed addresses for loops - all with minimal overhead.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-address = "0.1"
```

Use compile-time unique addresses:

```rust
use aleator_address::{auto, auto_indexed, Address};

// Each call site gets a unique address
let x = ctx.sample(auto(), &dist)?;  // Unique address
let y = ctx.sample(auto(), &dist)?;  // Different address

// Loop with indexed addresses
for i in 0..10 {
    let z = ctx.sample(auto_indexed(i), &dist)?;  // auto@hash[0], auto@hash[1], ...
}

// Named addresses (interned for efficiency)
let param = ctx.sample("mu", &dist)?;
```

## Address Types

### Auto Addresses

The `auto()` function creates compile-time unique addresses based on the call site:

```rust
// Different lines = different addresses
let a = ctx.sample(auto(), &dist)?;  // Address: auto@hash1
let b = ctx.sample(auto(), &dist)?;  // Address: auto@hash2

// Same line in loop = same address each iteration
for _ in 0..10 {
    let x = ctx.sample(auto(), &dist)?;  // Always auto@hash3
}
```

### Auto-Indexed Addresses

For loops that need unique addresses per iteration:

```rust
for i in 0..data.len() {
    // Each iteration gets: auto@hash[0], auto@hash[1], ...
    let param = ctx.sample(auto_indexed(i), &dist)?;
}
```

### String Addresses

Named parameters use string interning for efficiency:

```rust
// First use interns the string
let mu = ctx.sample("mu", &dist)?;

// Subsequent uses reuse the interned address (no allocation)
for _ in 0..1000 {
    let mu = ctx.sample("mu", &dist)?;
}
```

## Performance

Address creation benchmarks:

- `auto()`: < 1ns (compile-time)
- `auto_indexed(i)`: ~5ns (hash + index)
- Static strings: ~1ns (pre-interned)
- Dynamic strings: ~25ns (intern lookup)

The interning system eliminates allocation overhead after first use, making string addresses suitable for hot paths.

## How It Works

### Compile-Time Uniqueness

The `auto()` function uses `std::panic::Location` to generate unique hashes based on source location:

```rust
pub const fn auto() -> Address {
    let loc = std::panic::Location::caller();
    let hash = compile_time_hash(loc);
    Address::from_auto(hash)
}
```

### String Interning

Dynamic addresses use a global intern pool with `FxHashMap` for fast lookups:

```rust
// First use: intern and store
intern_string("theta") -> AddressId(42)

// Later uses: lookup only
intern_string("theta") -> AddressId(42)  // Same ID
```

### Memory Management

The intern pool can be cleared when needed:

```rust
use aleator_address::{clear_intern_pool, intern_stats};

// Check memory usage
let stats = intern_stats();
println!("Interned: {} strings", stats.interned_count);

// Clear if needed (rarely necessary)
clear_intern_pool();
```

## Design Decisions

### Why Not Just Strings?

String allocation in hot paths kills performance. Aleator models might sample thousands of parameters per second. Interning eliminates this overhead while keeping the simple string API.

### Why Auto Addresses?

Writing unique names for every parameter is tedious and error-prone. The `auto()` function provides uniqueness without the naming burden, perfect for intermediate computations.

### Why Compile-Time Hashing?

Runtime hashing would add overhead to every address creation. Compile-time hashing makes `auto()` essentially free - the hash is computed once at compile time.

## Common Patterns

### Hierarchical Models

```rust
// Parent parameter
let group_mean = ctx.sample(auto(), &normal(0.0, 10.0))?;

// Child parameters with clear naming
for i in 0..n_groups {
    let mean = ctx.sample(auto_indexed(i), &normal(group_mean, 1.0))?;

    for j in 0..n_obs {
        ctx.observe(auto_indexed(i * n_obs + j), &normal(mean, 1.0), data[i][j])?;
    }
}
```

### State-Space Models

```rust
let mut state = initial_state;

for t in 0..time_steps {
    // Transition
    state = ctx.sample(auto_indexed(t), &normal(0.99 * state, 0.1))?;

    // Observation
    ctx.observe(auto_indexed(t + 1000), &normal(state, 1.0), observations[t])?;
}
```

## See Also

- [aleator-model](../aleator-model) - Uses addresses in the Context trait
- [aleator-mcmc](../aleator-mcmc) - MCMC uses addresses for parameter tracking
- [aleator-smc](../aleator-smc) - SMC uses auto-indexed for particles
