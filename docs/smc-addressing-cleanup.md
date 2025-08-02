# SMC Addressing Cleanup Summary

## What Was Removed

1. **`time_auto()` wrapper**: Removed in favor of using `auto_indexed()` directly
   - Was just a thin wrapper that added no value
   - Users should use `auto_indexed(t)` from core

2. **`thread_time_indexed()` function**: Removed as it was inconsistent
   - Used format! internally which allocates
   - Users can use tuple syntax: `(format!("thread_{}", id), time)`
   - Or better: use `auto_indexed()` with proper call site separation

3. **`time_auto_block()` → `indexed_block()`**: Renamed for consistency
   - Now clearly indicates it creates indexed addresses
   - Still uses tuple-based indexing internally (can't use auto_indexed in array::from_fn)

## What Remains

1. **`time_indexed(base, time)`**: Kept as a convenience for named time series
   - Uses efficient tuple indexing
   - Clear semantic meaning

2. **`indexed_block<N>()`**: Pre-allocated address arrays
   - For tight loops where even minimal overhead matters
   - Uses tuple indexing with compile-time unique base

## Migration Guide

```rust
// Before
ctx.sample(time_auto(t), &dist)?;

// After
ctx.sample(auto_indexed(t), &dist)?;

// Before  
ctx.sample(thread_time_indexed("active", tid, t), &dist)?;

// After (option 1 - with allocation)
ctx.sample((format!("active_{}", tid), t), &dist)?;

// After (option 2 - better, no allocation)
// Use auto_indexed in a thread-specific function
fn thread_model(tid: usize, t: usize) {
    ctx.sample(auto_indexed(t), &dist)?;  // Unique per thread function
}

// Before
let addrs = time_auto_block::<100>();

// After
let addrs = indexed_block::<100>();
```

## Benefits

1. **Consistency**: One way to do indexed auto addresses (`auto_indexed`)
2. **Simplicity**: Removed redundant wrappers
3. **Performance**: Direct use of core primitives
4. **Clarity**: Functions do what their names suggest

## Updated Exports

```rust
// aleator-core exports
pub use address::{auto, auto_indexed, ...};

// aleator re-exports  
pub use aleator_core::{auto, auto_indexed, ...};

// aleator::smc exports (minimal, focused)
pub use address::{indexed_block, time_indexed};
```