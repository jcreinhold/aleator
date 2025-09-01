# aleator-address

Internal addressing system for deterministic execution tracking in Aleator probabilistic programs.

## ⚠️ Internal Implementation Detail

**This crate is an internal implementation detail of Aleator.** Users should never interact with addresses directly. All parameter access should be through names via the Context trait methods.

From the main Aleator API perspective:

- **Names**: Human-readable identifiers for result retrieval (`"mu"`, `"sigma"`)
- **Addresses**: Internal deterministic execution tracking for MCMC replay

## What This Crate Provides

This crate provides a context-owned addressing system that enables:

- **Deterministic execution tracking**: Same addresses across model runs for MCMC replay
- **Parallel execution**: No global state, each context owns its address counter
- **Compact encoding**: Addresses pack (SiteType, DistributionTypeId, Index) in 64 bits
- **Meaningful debugging**: Human-readable address format like `S:Normal:1`

## Architecture

### Address Structure

Addresses encode execution order in a compact 64-bit format:

```
Layout: [SiteType:2 bits][DistributionTypeId:8 bits][Index:54 bits]
```

- **SiteType**: Sample (S), Observe (O), or Factor (F)
- **DistributionTypeId**: Identifies the distribution type (0=Normal, 1=Beta, etc.)
- **Index**: Sequential counter per (SiteType, DistributionTypeId) combination

### Example Address Generation

```rust
use aleator_address::{AddressCounter, SiteType};

let mut counter = AddressCounter::new();

// First Normal sample: S:Normal:1
let addr1 = counter.next_address(SiteType::Sample, 0);

// Second Normal sample: S:Normal:2
let addr2 = counter.next_address(SiteType::Sample, 0);

// First Beta sample: S:Beta:1 (different distribution type)
let addr3 = counter.next_address(SiteType::Sample, 1);

// First Normal observe: O:Normal:1 (different site type)
let addr4 = counter.next_address(SiteType::Observe, 0);
```

## Key Types

### `Address`

Compact 64-bit representation of execution location:

```rust
pub struct Address(u64);

impl Address {
    pub fn encode(site: SiteType, type_id: u8, index: usize) -> Self;
    pub fn decode(&self) -> (SiteType, u8, usize);
    pub const fn raw(&self) -> u64;
    pub const fn from_raw(raw: u64) -> Self;
}

// Human-readable display: "S:Normal:1", "O:Beta:5", "F:Custom:10"
impl Display for Address { ... }
```

### `AddressCounter`

Context-owned counter for deterministic address generation:

```rust
pub struct AddressCounter {
    counts: FxHashMap<(SiteType, u8), usize>,
}

impl AddressCounter {
    pub fn new() -> Self;
    pub fn with_capacity(expected_sites: usize) -> Self;
    pub fn clear(&mut self);
    pub fn next_address(&mut self, site: SiteType, type_id: u8) -> Address;
    pub fn seed_from(&mut self, address: Address);
}
```

### `SiteType`

Enum identifying the type of probabilistic programming site:

```rust
#[repr(u8)]
pub enum SiteType {
    Sample = 0,   // Sample from a distribution
    Observe = 1,  // Observe a value from a distribution
    Factor = 2,   // Add a factor (log probability)
}
```

## Usage in Aleator

The addressing system is used internally by contexts:

```rust
// In MCMCContext implementation:
impl Context for MCMCContext {
    fn sample(&mut self, dist: &impl Distribution) -> Result<f64> {
        let type_id = dist.distribution_type_id();
        let address = self.address_counter.next_address(SiteType::Sample, type_id);

        // Use address for trace storage and replay...
        // Users never see the address directly
    }
}
```

## MCMC Replay Stability

The addressing system ensures stable addresses across model executions:

```rust
// Initial MCMC sampling
let mut counter1 = AddressCounter::new();
let addr1 = counter1.next_address(SiteType::Sample, 0); // S:Normal:1
let addr2 = counter1.next_address(SiteType::Sample, 0); // S:Normal:2

// MCMC replay with fresh counter
let mut counter2 = AddressCounter::new();
let replay1 = counter2.next_address(SiteType::Sample, 0); // S:Normal:1 (same!)
let replay2 = counter2.next_address(SiteType::Sample, 0); // S:Normal:2 (same!)

assert_eq!(addr1, replay1); // Addresses are stable
assert_eq!(addr2, replay2);
```

## Performance Characteristics

- **Address generation**: ~5ns per address (hash map lookup)
- **Address encoding/decoding**: ~1ns (bitwise operations)
- **Memory usage**: 16 bytes per unique (SiteType, DistributionTypeId) pair
- **Capacity**: 2^54 addresses per (SiteType, DistributionTypeId) combination

## Design Rationale

### Why Context-Owned Counters?

- **Parallel execution**: No global state or synchronization
- **Isolation**: Models can't interfere with each other
- **Replay**: Fresh counters generate identical addresses

### Why Encode Distribution Type?

- **Debugging**: `S:Normal:1` vs `S:Beta:1` shows what's happening
- **Type safety**: Prevents confusion between different distributions
- **Partial replay**: Can replay from specific distribution types

### Why 64-bit Encoding?

- **Compact**: Fits in CPU registers and cache lines
- **Fast**: Single integer comparisons and hashing
- **Sufficient**: 2^54 addresses per combination is effectively unlimited

## See Also

- [aleator-model](../aleator-model) - Context trait that uses addresses
- [aleator-mcmc](../aleator-mcmc) - MCMC implementation using address system
- [aleator-smc](../aleator-smc) - SMC implementation using address system
