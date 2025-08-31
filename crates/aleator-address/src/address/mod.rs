//! Simple address system with string interning for zero-allocation MCMC.
//!
//! This module provides a clean API for parameter addresses while eliminating
//! string allocations in hot paths through intelligent interning.

#![allow(clippy::inline_always)]

use fxhash::FxHashMap;
use std::cell::RefCell;
use std::panic::Location;

// Internal modules - not exposed to users
mod intern;

// Only expose AddressId internally within the crate
use intern::AddressId;

// These are now internal-only utilities
use intern::{get_address_string, intern_string};

// Test utilities - only available in test builds

use core::fmt;
use tracing::trace;

thread_local! {
    /// Tracks how many times each call site has been executed.
    static EXECUTION_COUNTS: RefCell<FxHashMap<u32, usize>> = RefCell::default();
}

/// Compile-time FNV-1a hash for source locations.
///
/// # Why FNV-1a?
/// FNV-1a provides excellent distribution for short strings (like file paths)
/// with extremely simple implementation suitable for const evaluation.
/// The 32-bit variant is sufficient for our use case (unique call sites).
#[allow(clippy::indexing_slicing)] // Safe: bounds checked by while condition, .get() not available in const fn
#[allow(clippy::arithmetic_side_effects)] // Safe: i is incremented within the loop
const fn fnv1a_hash_32(bytes: &[u8]) -> u32 {
    let mut hash = 2_166_136_261u32;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u32;
        hash = hash.wrapping_mul(16_777_619);
        i += 1;
    }
    hash
}

/// Hash source location components into unique identifier.
///
/// Combines file path, line, and column into a single 32-bit hash.
/// This is computed entirely at compile time for zero runtime cost.
const fn location_hash(file: &str, line: u32, column: u32) -> u32 {
    let mut hash = fnv1a_hash_32(file.as_bytes());

    // Mix in line number
    hash ^= line;
    hash = hash.wrapping_mul(16_777_619);

    // Mix in column for additional uniqueness
    hash ^= column;
    hash = hash.wrapping_mul(16_777_619);

    hash
}

/// Create address from current call site with execution counting.
///
/// Automatically handles loops by tracking execution count per call site.
/// Each call from the same location gets a unique index based on how many
/// times that location has been executed.
///
/// # Performance
/// - ~5ns per call (`HashMap` lookup + increment)
/// - Thread-local storage avoids synchronization
/// - Zero allocation after initial `HashMap` setup
///
/// # Example
/// ```rust,ignore
/// use aleator_address::here;
///
/// // Simple case - each call gets unique address
/// let x = here(); // (site1, 1)
/// let y = here(); // (site2, 1)
///
/// // Loop case - automatic unique addresses per iteration!
/// for t in 0..100 {
///     let z = here(); // (site3, 1), (site3, 2), ..., (site3, 100)
/// }
/// ```
#[inline]
#[track_caller]
#[allow(clippy::arithmetic_side_effects)]
pub fn here() -> Address {
    let location = Location::caller();
    let site_id = location_hash(location.file(), location.line(), location.column());

    EXECUTION_COUNTS.with(|counts| {
        let mut map = counts.borrow_mut();
        let count = map.entry(site_id).or_insert(0);
        *count += 1;
        Address(AddressId::AutoIndexed(site_id, *count))
    })
}

#[cfg(test)]
/// Reset the execution counts for the current thread.
///
/// This is primarily for testing to ensure deterministic behavior.
pub fn reset_execution_counts() {
    EXECUTION_COUNTS.with(|counts| counts.borrow_mut().clear());
}

/// Address for identifying parameters in probabilistic models.
///
/// Internally uses string interning to eliminate allocation overhead
/// in hot paths while maintaining a simple API.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Address(AddressId);

impl Address {
    /// Get the string representation for debugging.
    /// This allocates a string by looking up the interned value.
    /// Internal use only - not part of public API.
    #[cfg(test)]
    pub(crate) fn as_str(&self) -> String {
        get_address_string(self.0).unwrap_or_else(|| "<invalid address>".into())
    }

    /// Internal method for getting the ID (only for tests).
    #[cfg(test)]
    pub(crate) const fn id(&self) -> AddressId {
        self.0
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = get_address_string(self.0).unwrap_or_else(|| "<invalid address>".into());
        write!(f, "{s}")
    }
}

// From implementations replace the old IntoAddress trait
// This is more idiomatic and gives us Into for free

// String slices use content-based interning
impl From<&str> for Address {
    #[inline]
    fn from(s: &str) -> Self {
        // Simply intern the string - no caching of pointers
        // The intern pool already provides efficient lookups
        Self(intern_string(s))
    }
}

// We explicitly DON'T implement From<String> to avoid heap allocation footguns.
// Users should use &str literals or ("base", index) tuples instead.

// Tuple support for indexed addresses - zero allocation!
impl From<(&str, usize)> for Address {
    #[inline]
    fn from((base, index): (&str, usize)) -> Self {
        let base_id = intern_string(base);
        // Extract the raw ID from Simple variant
        match base_id {
            AddressId::Simple(raw_id) => {
                let addr = Self(AddressId::Indexed(raw_id, index));
                trace!(base = base, index = index, "Created indexed address from tuple");
                addr
            }
            AddressId::Indexed(_, _) => {
                // This should never happen as intern_string only creates Simple variants
                // But we handle it gracefully to avoid panics in production
                tracing::error!("Unexpected Indexed variant from intern_string");
                Self(base_id)
            }
            AddressId::AutoIndexed(_, _) => {
                tracing::error!("Unexpected AutoIndexed variant from intern_string");
                Self(base_id)
            }
        }
    }
}

// We also don't support (String, usize) to avoid heap allocations

// Support for i32 indices (common with literals)
impl From<(&str, i32)> for Address {
    #[inline]
    fn from((base, index): (&str, i32)) -> Self {
        let base_id = intern_string(base);
        match base_id {
            AddressId::Simple(raw_id) => Self(AddressId::Indexed(raw_id, index as usize)),
            AddressId::Indexed(_, _) => {
                tracing::error!("Unexpected Indexed variant from intern_string");
                Self(base_id)
            }
            AddressId::AutoIndexed(_, _) => {
                tracing::error!("Unexpected AutoIndexed variant from intern_string");
                Self(base_id)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]

    use super::*;

    #[test]
    fn test_from_conversions() {
        // Test all From implementations
        let a1: Address = "test".into();
        let a2: Address = ("indexed", 42).into();
        let a3: Address = ("indexed", 42i32).into();

        // String conversions should produce same result
        assert_eq!(a1.as_str(), "test");

        // Indexed conversions should work
        assert!(a2.as_str().contains("42"));
        assert!(a3.as_str().contains("42"));
    }

    #[test]
    fn test_string_interning() {
        // Same string should produce same address via interning
        let a1: Address = "cached".into();
        let a2: Address = "cached".into();
        assert_eq!(a1.id(), a2.id());
    }

    #[test]
    #[allow(clippy::panic)] // Panics are appropriate in test code
    fn test_here_uniqueness() {
        reset_execution_counts(); // Ensure clean state

        let a1 = here(); // Line 1, execution 1
        let a2 = here(); // Line 2, execution 1

        // Different lines should produce different addresses
        match (a1.id(), a2.id()) {
            (AddressId::AutoIndexed(h1, c1), AddressId::AutoIndexed(h2, c2)) => {
                assert_ne!(h1, h2, "Different lines should produce different site hashes");
                assert_eq!(c1, 1, "First execution should have count 1");
                assert_eq!(c2, 1, "First execution should have count 1");
            }
            (id1, id2) => {
                panic!("here() should produce AddressId::AutoIndexed variant, but got {id1:?} and {id2:?}");
            }
        }

        // Loop simulation - same call site, multiple executions
        reset_execution_counts();
        let mut loop_addresses = Vec::new();
        for _ in 0..3 {
            loop_addresses.push(here()); // Same line, multiple executions
        }

        // All should have same hash but different counts
        for (i, addr) in loop_addresses.iter().enumerate() {
            match addr.id() {
                AddressId::AutoIndexed(_hash, count) => {
                    assert_eq!(count, i + 1, "Execution count should increment");
                }
                id => {
                    panic!("here() should produce AddressId::AutoIndexed variant, but got {id:?}");
                }
            }
        }
    }

    #[test]
    fn test_here_deterministic() {
        reset_execution_counts();

        fn get_here_twice() -> (Address, Address) {
            (here(), here()) // Same line, different columns
        }

        let (a1, a2) = get_here_twice();
        reset_execution_counts(); // Reset for second call
        let (b1, b2) = get_here_twice();

        // Same call sites should produce same site hashes
        match ((a1.id(), b1.id()), (a2.id(), b2.id())) {
            (
                (AddressId::AutoIndexed(h1a, _), AddressId::AutoIndexed(h1b, _)),
                (AddressId::AutoIndexed(h2a, _), AddressId::AutoIndexed(h2b, _)),
            ) => {
                assert_eq!(h1a, h1b, "Same location should produce same site hash");
                assert_eq!(h2a, h2b, "Same location should produce same site hash");
            }
            _ => panic!("Expected AutoIndexed addresses"),
        }
    }

    #[test]
    fn test_here_display() {
        reset_execution_counts();
        let addr = here();
        let display = format!("{addr}");

        // Should show as here@<hash>[count]
        assert!(
            display.starts_with("here@"),
            "here() address should display as 'here@<hash>[count]'"
        );
        assert!(display.contains("[1]"), "First execution should show count [1]");
    }

    #[test]
    fn test_here_loop_simulation() {
        reset_execution_counts();

        // Simulate a loop with here()
        let mut addresses = Vec::new();
        for _ in 0..5 {
            addresses.push(here()); // Same call site, multiple executions
        }

        // All should be unique with incrementing counts
        let mut hashes = Vec::new();
        for (i, addr) in addresses.iter().enumerate() {
            match addr.id() {
                AddressId::AutoIndexed(hash, count) => {
                    assert_eq!(count, i + 1, "Count should increment with each execution");
                    hashes.push(hash);
                }
                _ => panic!("here() should produce AutoIndexed variant"),
            }
        }

        // All hashes should be the same (same call site)
        for hash in &hashes[1..] {
            assert_eq!(*hash, hashes[0], "Same call site should have same hash");
        }
    }
}
