# Address System Simplification

## Summary

We've successfully simplified the Aleator address system by removing redundant SMC-specific wrappers and promoting direct use of core primitives.

## Changes Made

### 1. Deleted `aleator/src/smc/address.rs`
This module contained:
- `time_indexed(base, time)` - Just called `(base, time).into_address()`
- `indexed_block<N>()` - Pre-allocated addresses with minimal benefit
- `time_auto()` - Wrapper around `auto_indexed()`
- `thread_time_indexed()` - Used format! internally (allocation)

### 2. Updated All Code to Use Core Primitives

**Before:**
```rust
ctx.sample(time_indexed("x", t), &dist)?;
ctx.sample(time_auto(t), &dist)?;
```

**After:**
```rust
ctx.sample(("x", t), &dist)?;        // For named indexing
ctx.sample(auto_indexed(t), &dist)?;  // For auto indexing
```

### 3. Benefits

1. **Reduced API Surface**: Users have fewer confusing choices
2. **Better Performance**: Direct use of `auto_indexed()` (<1ns) vs wrappers
3. **Consistency**: One way to do each type of addressing
4. **Simplicity**: No domain-specific wrappers to learn

## Available Address Types

Users now have a clear, minimal set of addressing options:

1. **Simple strings**: `"parameter"`
2. **Auto addresses**: `auto()` - compile-time unique
3. **Auto indexed**: `auto_indexed(i)` - compile-time unique + index
4. **Named indexed**: `("name", i)` - explicit name + index

## Migration

For any code using the removed functions:

- `time_indexed(name, t)` → `(name, t)`
- `time_auto(t)` → `auto_indexed(t)`
- `thread_time_indexed(name, tid, t)` → `(format!("{}_{}", name, tid), t)`
- `indexed_block<N>()` → Just use `auto_indexed(i)` directly

## Performance Note

`auto_indexed()` provides <1ns addressing with zero allocation, making it ideal for hot paths in particle filters and MCMC samplers.