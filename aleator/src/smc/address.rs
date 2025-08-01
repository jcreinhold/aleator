//! SMC-specific addressing utilities for time-indexed parameters
//!
//! This module provides specialized addressing functions for Sequential Monte Carlo,
//! particularly for time-indexed parameters common in state-space models.

use aleator_core::{Address, AddressId, IntoAddress, auto};

/// Create a time-indexed auto address for SMC models.
///
/// This function generates a compile-time unique address that includes
/// a runtime time index, perfect for state-space models where parameters
/// evolve over time.
///
/// # Performance
///
/// This function has minimal runtime cost:
/// - Base address computed at compile time via `#[track_caller]`
/// - Zero allocations - directly creates `AutoIndexed` variant
/// - No string conversion needed
///
/// # How It Works
///
/// Uses `#[track_caller]` to get a unique address for each call site,
/// then combines it with the runtime time index. Each call site gets
/// its own unique base address, unlike a wrapper function approach.
///
/// # Example
///
/// ```rust
/// use aleator::smc::time_auto;
/// use aleator::Context;
/// use aleator_core::distributions::normal;
///
/// # use aleator::smc::SMCContext;
/// # use aleator_core::ContextError;
/// # fn example() -> Result<(), ContextError> {
/// # let mut ctx = SMCContext::new();
/// for t in 0..100 {
///     // Each call site + time combination gets unique address
///     let x_t = ctx.sample(time_auto(t), &normal(0.0, 1.0))?;
///
///     // Different call site, different base address
///     let y_t = ctx.sample(time_auto(t), &normal(x_t, 0.1))?;
/// }
/// # Ok(())
/// # }
/// ```
#[inline]
#[track_caller]
pub fn time_auto(time: usize) -> Address {
    // Get the source location where time_auto was called
    let location = std::panic::Location::caller();

    // Use the FNV-1a hash function to create a unique hash
    // This matches the implementation in aleator-core/src/address/mod.rs
    let mut hash = 2_166_136_261u32;

    // Hash the file path
    for byte in location.file().bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(16_777_619);
    }

    // Mix in line number
    hash ^= location.line();
    hash = hash.wrapping_mul(16_777_619);

    // Mix in column for additional uniqueness
    hash ^= location.column();
    hash = hash.wrapping_mul(16_777_619);

    // Create an AutoIndexed address directly
    Address::from_id(AddressId::AutoIndexed(hash, time))
}

/// Create a hierarchical time-indexed address.
///
/// Useful for models with multiple variables at each timestep that need
/// explicit naming while maintaining time indexing.
///
/// # Example
///
/// ```rust
/// use aleator::smc::time_indexed;
/// use aleator::Context;
/// use aleator_core::distributions::normal;
///
/// # use aleator::smc::SMCContext;
/// # use aleator_core::ContextError;
/// # fn example() -> Result<(), ContextError> {
/// # let mut ctx = SMCContext::new();
/// for t in 0..100 {
///     // Explicit names with time indexing
///     let x_t = ctx.sample(time_indexed("x", t), &normal(0.0, 1.0))?;
///     let v_t = ctx.sample(time_indexed("v", t), &normal(0.0, 0.1))?;
/// }
/// # Ok(())
/// # }
/// ```
#[inline]
pub fn time_indexed<S: AsRef<str>>(base: S, time: usize) -> Address {
    // Leverage existing tuple support in IntoAddress trait
    (base.as_ref(), time).into_address()
}

/// Create a thread-and-time-indexed address for concurrent models.
///
/// Useful for SMC models tracking multiple threads/agents over time.
///
/// # Example
///
/// ```rust
/// use aleator::smc::thread_time_indexed;
/// use aleator::Context;
/// use aleator_core::distributions::bernoulli;
///
/// # use aleator::smc::SMCContext;
/// # use aleator_core::ContextError;
/// # fn example() -> Result<(), ContextError> {
/// # let mut ctx = SMCContext::new();
/// for t in 0..100 {
///     for thread_id in 0..4 {
///         // Each thread at each time gets a unique address
///         let active = ctx.sample(
///             thread_time_indexed("active", thread_id, t),
///             &bernoulli(0.5)
///         )?;
///     }
/// }
/// # Ok(())
/// # }
/// ```
#[inline]
pub fn thread_time_indexed<S: AsRef<str>>(base: S, thread_id: usize, time: usize) -> Address {
    // Create a composite key that leverages the existing indexing system
    // Format: "base_thread{thread_id}"[time]
    let thread_key = format!("{}_{}", base.as_ref(), thread_id);
    (thread_key, time).into_address()
}

/// Create a block of time-indexed addresses at compile time.
///
/// Useful for models that need to pre-allocate addresses for performance.
///
/// # Example
///
/// ```rust
/// use aleator::smc::{time_auto_block, SMCContext};
/// use aleator::Context;
/// use aleator_core::distributions::normal;
///
/// # use aleator_core::ContextError;
/// # fn example() -> Result<(), ContextError> {
/// # let mut ctx = SMCContext::new();
/// // Pre-compute addresses for better cache locality
/// let x_addresses = time_auto_block::<100>();
///
/// for t in 0..100 {
///     let x_t = ctx.sample(x_addresses[t], &normal(0.0, 1.0))?;
/// }
/// # Ok(())
/// # }
/// ```
#[inline]
#[track_caller]
pub fn time_auto_block<const N: usize>() -> [Address; N] {
    // Get base auto address
    let base = auto();
    let base_str = base.as_str();

    // Pre-compute all addresses
    // We use std::array::from_fn which is const-stable
    std::array::from_fn(|i| (base_str.as_str(), i).into_address())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]

    use super::*;

    #[test]
    fn test_time_auto_uniqueness() {
        // Same time, different call sites
        let a1 = time_auto(0); // Line 1
        let a2 = time_auto(0); // Line 2
        assert_ne!(
            a1.id(),
            a2.id(),
            "Different call sites should produce different addresses"
        );

        // Same call site, different times
        let addresses: Vec<Address> = (0..10).map(time_auto).collect();

        // All should be unique
        for i in 0..addresses.len() {
            for j in (i + 1)..addresses.len() {
                assert_ne!(
                    addresses[i].id(),
                    addresses[j].id(),
                    "Different times should produce different addresses"
                );
            }
        }

        // Verify the address type is AutoIndexed
        match addresses[0].id() {
            AddressId::AutoIndexed(_, time) => {
                assert_eq!(time, 0, "First address should have time index 0");
            }
            _ => panic!("time_auto should create AutoIndexed addresses"),
        }

        // Test display format
        let addr_str = a1.as_str();
        assert!(
            addr_str.starts_with("auto@"),
            "Auto addresses should display with auto@ prefix"
        );
        assert!(addr_str.contains("[0]"), "Time index should be shown in display");
    }

    #[test]
    fn test_time_indexed() {
        let x0 = time_indexed("x", 0);
        let x1 = time_indexed("x", 1);
        let y0 = time_indexed("y", 0);

        assert_ne!(x0.id(), x1.id(), "Different times should differ");
        assert_ne!(x0.id(), y0.id(), "Different bases should differ");
    }

    #[test]
    fn test_time_auto_block() {
        let block1 = time_auto_block::<5>(); // Line 1
        let block2 = time_auto_block::<5>(); // Line 2

        // Different call sites should produce different blocks
        assert_ne!(block1[0].id(), block2[0].id());

        // Within a block, all addresses should be unique
        for i in 0..5 {
            for j in (i + 1)..5 {
                assert_ne!(block1[i].id(), block1[j].id());
            }
        }
    }
}
