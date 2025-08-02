# Indexed Auto Address Design Analysis

## Background

The current system has:
- `auto()` function that creates compile-time unique addresses using `#[track_caller]`
- `AddressId::AutoIndexed(u32, usize)` variant already defined in core
- `time_auto()` function in SMC that duplicates hash calculation logic
- Performance benchmarks showing auto addressing is 43% faster than format!

## Design Alternatives

### Alternative 1: Core `auto_indexed()` Function

```rust
// In aleator-core/src/address/mod.rs
#[inline]
#[track_caller]
pub const fn auto_indexed(index: usize) -> Address {
    let location = std::panic::Location::caller();
    let hash = location_hash(location.file(), location.line(), location.column());
    Address(AddressId::AutoIndexed(hash, index))
}
```

**Pros:**
- Zero runtime cost - compile-time hash calculation
- Consistent with existing `auto()` implementation
- Reuses existing infrastructure
- Single source of truth for hash calculation
- Works for any indexed use case (time, particle, thread, etc.)

**Cons:**
- Requires importing from core for SMC use cases
- Generic name may not be immediately obvious for time-series

### Alternative 2: Generic `indexed()` Function with Auto Detection

```rust
// In aleator-core/src/address/mod.rs
#[inline]
#[track_caller]
pub fn indexed(index: usize) -> Address {
    auto_indexed(index)  // Delegates to Alternative 1
}
```

**Pros:**
- Shorter, more ergonomic name
- Clear intent - "I want an indexed address"
- Still leverages compile-time uniqueness

**Cons:**
- Name collision potential with user variables
- Less explicit about auto behavior

### Alternative 3: Trait-Based Approach

```rust
// In aleator-core/src/address/mod.rs
pub trait Indexable {
    fn index(self, idx: usize) -> Address;
}

impl Indexable for Address {
    #[inline]
    fn index(self, idx: usize) -> Address {
        match self.0 {
            AddressId::Auto(hash) => Address(AddressId::AutoIndexed(hash, idx)),
            _ => panic!("Can only index auto addresses"),
        }
    }
}

// Usage: auto().index(t)
```

**Pros:**
- Composable design
- Clear relationship between auto and indexed
- Type-safe - can only index auto addresses

**Cons:**
- Runtime check (though could be optimized out)
- Two-step process less ergonomic than single function
- Panic on misuse

### Alternative 4: Const Generic Approach

```rust
// In aleator-core/src/address/mod.rs
#[inline]
#[track_caller]
pub const fn auto_array<const N: usize>() -> [Address; N] {
    // Would need const for loop support (not yet stable)
    // For now, would need macro generation
}
```

**Pros:**
- Pre-computed addresses for maximum performance
- Zero allocation for fixed-size loops
- Cache-friendly sequential access

**Cons:**
- Requires const generics and array initialization
- Less flexible than runtime indexing
- Current Rust limitations on const evaluation

### Alternative 5: SMC-Specific Wrappers Around Core Function

```rust
// In aleator-core/src/address/mod.rs
#[inline]
#[track_caller]
pub const fn auto_indexed(index: usize) -> Address {
    let location = std::panic::Location::caller();
    let hash = location_hash(location.file(), location.line(), location.column());
    Address(AddressId::AutoIndexed(hash, index))
}

// In aleator/src/smc/address.rs
#[inline]
#[track_caller]
pub fn time(t: usize) -> Address {
    auto_indexed(t)
}

#[inline]
#[track_caller]
pub fn particle(p: usize) -> Address {
    auto_indexed(p)
}
```

**Pros:**
- Domain-specific names for clarity
- Leverages core infrastructure
- Zero overhead wrappers
- Can add domain-specific documentation

**Cons:**
- Multiple names for same functionality
- Potential confusion about which to use

## Performance Analysis

All alternatives have identical runtime performance:
- Compile-time hash calculation: 0ns
- Runtime cost: storing two values (u32 hash + usize index)
- No string allocation or interning
- Direct variant construction

Memory usage is identical:
- 16 bytes per address (8 byte discriminant + 4 byte hash + 8 byte index with padding)

## Recommendation

**Optimal Solution: Alternative 1 + Alternative 5**

Implement `auto_indexed()` in core as the fundamental primitive, then provide domain-specific wrappers in modules that need them.

### Rationale:

1. **Consistency**: Follows the same pattern as `auto()` - single primitive in core
2. **Performance**: Zero runtime cost, compile-time hash calculation
3. **Simplicity**: Single source of truth for indexed auto addresses
4. **Flexibility**: Modules can add semantic wrappers as needed
5. **Discoverability**: Core function is obvious parallel to `auto()`

### Implementation Priority:

1. Add `auto_indexed()` to `aleator-core/src/address/mod.rs`
2. Update `time_auto()` to use `auto_indexed()` internally
3. Remove duplicate hash calculation code
4. Add comprehensive tests and benchmarks
5. Document performance characteristics and use cases
6. Consider deprecating `time_auto()` in favor of just `auto_indexed()`

### Naming Considerations:

After careful consideration of Orwell's principles:
- `auto_indexed()` - Clear, precise, follows existing convention
- `indexed()` - Too generic, could clash with user code
- `auto_idx()` - Abbreviation reduces clarity
- `iauto()` - Unclear, breaks naming pattern

The name `auto_indexed()` best communicates:
1. It's related to `auto()` (compile-time uniqueness)
2. It takes an index parameter
3. It follows Rust naming conventions (snake_case, descriptive)