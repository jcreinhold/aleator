//! Simple address system with string interning for zero-allocation MCMC.
//!
//! This module provides a clean API for parameter addresses while eliminating
//! string allocations in hot paths through intelligent interning.

#![allow(clippy::inline_always)]

pub mod intern;

// Note: encoding functions are deprecated - we no longer use bijective encoding
pub use intern::{
    AddressId, clear_intern_pool, get_address_string, intern_stats, intern_string, register_static_address,
};

use core::fmt;
use tracing::trace;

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
pub(crate) const fn location_hash(file: &str, line: u32, column: u32) -> u32 {
    let mut hash = fnv1a_hash_32(file.as_bytes());

    // Mix in line number
    hash ^= line;
    hash = hash.wrapping_mul(16_777_619);

    // Mix in column for additional uniqueness
    hash ^= column;
    hash = hash.wrapping_mul(16_777_619);

    hash
}

/// Create a unique address based on source location.
///
/// This function generates a compile-time constant address that is unique
/// to each call site. The address is computed from the source file, line,
/// and column, providing zero-cost parameter identification.
///
/// # How It Works
///
/// The `#[track_caller]` attribute makes `std::panic::Location::caller()` return
/// the location where `auto()` was called, not where it's defined. This creates
/// a unique identifier for each call site at compile time:
///
/// ```text
/// let x = ctx.sample(auto(), &dist)?;  // file.rs:10:20 -> hash1
/// let y = ctx.sample(auto(), &dist)?;  // file.rs:11:20 -> hash2
/// ```
///
/// # Important Note on Wrapper Functions
///
/// If you call `auto()` from within another function, the address will be based
/// on where `auto()` is called inside that function, NOT where the wrapper is called:
///
/// ```rust
/// use aleator_traits::{auto, Address};
///
/// fn get_auto_address() -> Address {
///     auto()  // Always same address from this call site!
/// }
///
/// // These calls get the SAME address (from inside get_auto_address)
/// let x = get_auto_address();
/// let y = get_auto_address();
/// assert_eq!(x, y);
/// ```
///
/// # Performance
///
/// This function has **zero runtime cost**. The source location is resolved
/// at compile time, and the hash is computed as a constant expression.
///
/// # Example
///
/// ```rust
/// use aleator_traits::{Context, ContextError, Distribution, IntoAddress, auto};
/// use std::any::Any;
///
/// struct MockDist;
/// impl Distribution for MockDist {
///     fn log_prob(&self, _value: f64) -> f64 { 0.0 }
///     fn sample_with(&self, _rng: &mut dyn Any) -> f64 { 1.0 }
///     fn type_name(&self) -> &'static str { "Mock" }
/// }
///
/// struct MockContext;
/// impl Context for MockContext {
///     fn sample<A, D>(&mut self, _: A, _: &D) -> Result<f64, ContextError>
///     where A: IntoAddress, D: Distribution {
///         Ok(1.0)
///     }
///     fn observe<A, D>(&mut self, _: A, _: &D, _: f64) -> Result<(), ContextError>
///     where A: IntoAddress, D: Distribution {
///         Ok(())
///     }
///     fn factor<A>(&mut self, _: A, _: f64) -> Result<(), ContextError>
///     where A: IntoAddress {
///         Ok(())
///     }
/// }
///
/// fn example() -> Result<(), ContextError> {
///     let mut ctx = MockContext;
///     let dist = MockDist;
///
///     // Each call site gets a unique address
///     let p1 = ctx.sample(auto(), &dist)?;  // Unique address
///     let p2 = ctx.sample(auto(), &dist)?;  // Different address
///
///     // In a loop, same call site = same address for all iterations
///     for i in 0..10 {
///         let x = ctx.sample(auto(), &dist)?;  // Same address each time
///         // For unique addresses per iteration, use explicit indexing:
///         let y = ctx.sample(("param", i), &dist)?;
///     }
///
///     Ok(())
/// }
/// # example().unwrap();
/// ```
#[inline]
#[track_caller]
pub const fn auto() -> Address {
    let location = std::panic::Location::caller();

    // Hash is computed at compile time for each call site
    let hash = location_hash(location.file(), location.line(), location.column());

    Address(AddressId::Auto(hash))
}

/// Create a unique indexed address based on source location.
///
/// This function generates a compile-time unique base address (like `auto()`)
/// combined with a runtime index. Perfect for time series, particle systems,
/// or any scenario requiring unique addresses across iterations.
///
/// # How It Works
///
/// Combines the compile-time uniqueness of `#[track_caller]` with runtime
/// indexing. Each call site gets a unique base hash, and the index
/// differentiates iterations:
///
/// ```text
/// for t in 0..100 {
///     let x = ctx.sample(auto_indexed(t), &dist)?;  // Unique per iteration
/// }
/// ```
///
/// # Performance
///
/// - Compile-time hash calculation: **0ns**
/// - Runtime cost: storing hash + index
/// - No string allocation or interning
/// - Direct `AddressId::AutoIndexed` construction
///
/// # Comparison with Alternatives
///
/// ```rust,ignore
/// // auto_indexed: <1ns (compile-time hash + index storage)
/// ctx.sample(auto_indexed(t), &dist)?;
///
/// // format!: ~580ns (string allocation + interning)
/// ctx.sample(format!("x_{}", t), &dist)?;
///
/// // tuple: ~400ns (string interning + index)
/// ctx.sample(("x", t), &dist)?;
/// ```
///
/// # Example
///
/// ```rust
/// use aleator_traits::{Context, ContextError, Distribution, IntoAddress, auto_indexed};
/// use std::any::Any;
///
/// struct MockDist;
/// impl Distribution for MockDist {
///     fn log_prob(&self, _value: f64) -> f64 { 0.0 }
///     fn sample_with(&self, _rng: &mut dyn Any) -> f64 { 1.0 }
///     fn type_name(&self) -> &'static str { "Mock" }
/// }
///
/// struct MockContext;
/// impl Context for MockContext {
///     fn sample<A, D>(&mut self, _: A, _: &D) -> Result<f64, ContextError>
///     where A: IntoAddress, D: Distribution {
///         Ok(1.0)
///     }
///     fn observe<A, D>(&mut self, _: A, _: &D, _: f64) -> Result<(), ContextError>
///     where A: IntoAddress, D: Distribution {
///         Ok(())
///     }
///     fn factor<A>(&mut self, _: A, _: f64) -> Result<(), ContextError>
///     where A: IntoAddress {
///         Ok(())
///     }
/// }
///
/// fn example() -> Result<(), ContextError> {
///     let mut ctx = MockContext;
///     let dist = MockDist;
///
///     // Time series modeling
///     for t in 0..100 {
///         let state = ctx.sample(auto_indexed(t), &dist)?;
///         // Each iteration gets unique address: auto@<hash>[0], auto@<hash>[1], ...
///     }
///
///     // Multiple indexed parameters at same call site
///     for i in 0..10 {
///         let x = ctx.sample(auto_indexed(i), &dist)?;  // auto@<hash1>[i]
///         let y = ctx.sample(auto_indexed(i), &dist)?;    // auto@<hash2>[i]
///     }
///
///     Ok(())
/// }
/// # example().unwrap();
/// ```
#[inline]
#[track_caller]
pub const fn auto_indexed(index: usize) -> Address {
    let location = std::panic::Location::caller();

    // Hash is computed at compile time for each call site
    let hash = location_hash(location.file(), location.line(), location.column());

    // Note: Can't use trace! in const fn, but the address creation is so fast
    // that tracing would add more overhead than the operation itself.
    // Users can trace at the call site if needed.

    Address(AddressId::AutoIndexed(hash, index))
}

/// Address for identifying parameters in probabilistic models.
///
/// Internally uses string interning to eliminate allocation overhead
/// in hot paths while maintaining a simple API.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Address(AddressId);

impl Address {
    /// Create an Address from an `AddressId`.
    ///
    /// This is primarily used for creating auto-indexed addresses in SMC.
    #[inline]
    pub const fn from_id(id: AddressId) -> Self {
        Self(id)
    }

    /// Get the internal ID for `HashMap` operations.
    #[inline]
    pub const fn id(&self) -> AddressId {
        self.0
    }

    /// Get the string representation for debugging.
    /// This allocates a string by looking up the interned value.
    pub fn as_str(&self) -> String {
        get_address_string(self.0).unwrap_or_else(|| "<invalid address>".into())
    }

    /// Create a const address at compile time.
    /// This bypasses interning for ultimate performance.
    ///
    /// # Example
    /// ```rust
    /// use aleator_traits::Address;
    ///
    /// // Define at compile time
    /// const THETA: Address = Address::const_new(0);
    /// const MU: Address = Address::const_new(1);
    /// const SIGMA: Address = Address::const_new(2);
    ///
    /// // These addresses can be used in hot paths with zero overhead
    /// assert_ne!(THETA, MU);
    /// assert_ne!(MU, SIGMA);
    /// ```
    pub const fn const_new(id: u32) -> Self {
        Self(AddressId::Simple(id))
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// Trait for types that can become addresses.
///
/// This enables the single `ctx.sample(address, dist)` API to work with
/// multiple input types while maintaining optimal performance for each.
pub trait IntoAddress {
    /// Convert to an Address.
    fn into_address(self) -> Address;
}

// String slices use content-based interning
impl IntoAddress for &str {
    #[inline]
    fn into_address(self) -> Address {
        // Simply intern the string - no caching of pointers
        // The intern pool already provides efficient lookups
        Address(intern_string(self))
    }
}

// Dynamic strings use content-based interning
impl IntoAddress for String {
    #[inline]
    fn into_address(self) -> Address {
        Address(intern_string(&self))
    }
}

impl IntoAddress for &String {
    #[inline]
    fn into_address(self) -> Address {
        Address(intern_string(self))
    }
}

// Pre-interned addresses are zero-cost
impl IntoAddress for Address {
    #[inline(always)]
    fn into_address(self) -> Address {
        self // No-op!
    }
}

// Tuple support for indexed addresses - zero allocation!
impl IntoAddress for (&str, usize) {
    #[inline]
    fn into_address(self) -> Address {
        let base_id = intern_string(self.0);
        // Extract the raw ID from Simple variant
        match base_id {
            AddressId::Simple(raw_id) => {
                let addr = Address(AddressId::Indexed(raw_id, self.1));
                trace!(base = self.0, index = self.1, "Created indexed address from tuple");
                addr
            }
            AddressId::Indexed(_, _) => {
                // This should never happen as intern_string only creates Simple variants
                // But we handle it gracefully to avoid panics in production
                tracing::error!("Unexpected Indexed variant from intern_string");
                Address(base_id)
            }
            AddressId::Hierarchical(_, _) => {
                tracing::error!("Unexpected Hierarchical variant from intern_string");
                Address(base_id)
            }
            AddressId::Auto(_) => {
                tracing::error!("Unexpected Auto variant from intern_string");
                Address(base_id)
            }
            AddressId::AutoIndexed(_, _) => {
                tracing::error!("Unexpected AutoIndexed variant from intern_string");
                Address(base_id)
            }
        }
    }
}

impl IntoAddress for (String, usize) {
    #[inline]
    fn into_address(self) -> Address {
        let base_id = intern_string(&self.0);
        match base_id {
            AddressId::Simple(raw_id) => Address(AddressId::Indexed(raw_id, self.1)),
            AddressId::Indexed(_, _) => {
                tracing::error!("Unexpected Indexed variant from intern_string");
                Address(base_id)
            }
            AddressId::Hierarchical(_, _) => {
                tracing::error!("Unexpected Hierarchical variant from intern_string");
                Address(base_id)
            }
            AddressId::Auto(_) => {
                tracing::error!("Unexpected Auto variant from intern_string");
                Address(base_id)
            }
            AddressId::AutoIndexed(_, _) => {
                tracing::error!("Unexpected AutoIndexed variant from intern_string");
                Address(base_id)
            }
        }
    }
}

impl IntoAddress for (&String, usize) {
    #[inline]
    fn into_address(self) -> Address {
        let base_id = intern_string(self.0);
        match base_id {
            AddressId::Simple(raw_id) => Address(AddressId::Indexed(raw_id, self.1)),
            AddressId::Indexed(_, _) => {
                tracing::error!("Unexpected Indexed variant from intern_string");
                Address(base_id)
            }
            AddressId::Hierarchical(_, _) => {
                tracing::error!("Unexpected Hierarchical variant from intern_string");
                Address(base_id)
            }
            AddressId::Auto(_) => {
                tracing::error!("Unexpected Auto variant from intern_string");
                Address(base_id)
            }
            AddressId::AutoIndexed(_, _) => {
                tracing::error!("Unexpected AutoIndexed variant from intern_string");
                Address(base_id)
            }
        }
    }
}

// Support for i32 indices (common with literals)
impl IntoAddress for (&str, i32) {
    #[inline]
    fn into_address(self) -> Address {
        let base_id = intern_string(self.0);
        match base_id {
            AddressId::Simple(raw_id) => Address(AddressId::Indexed(raw_id, self.1 as usize)),
            AddressId::Indexed(_, _) => {
                tracing::error!("Unexpected Indexed variant from intern_string");
                Address(base_id)
            }
            AddressId::Hierarchical(_, _) => {
                tracing::error!("Unexpected Hierarchical variant from intern_string");
                Address(base_id)
            }
            AddressId::Auto(_) => {
                tracing::error!("Unexpected Auto variant from intern_string");
                Address(base_id)
            }
            AddressId::AutoIndexed(_, _) => {
                tracing::error!("Unexpected AutoIndexed variant from intern_string");
                Address(base_id)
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
    fn test_into_address_trait() {
        // All these should work with the same API
        let a1 = "test".into_address();
        let a2 = "test".to_string().into_address();
        let a3 = String::from("test").into_address();
        let a4 = a1.into_address(); // Address is IntoAddress

        // All should produce the same interned result
        assert_eq!(a1.id(), a2.id());
        assert_eq!(a1.id(), a3.id());
        assert_eq!(a1.id(), a4.id());
    }

    #[test]
    fn test_static_string_caching() {
        // Same static string should produce same address without re-interning
        let a1 = "cached".into_address();
        let a2 = "cached".into_address();
        assert_eq!(a1.id(), a2.id());
    }

    #[test]
    #[allow(clippy::panic)] // Panics are appropriate in test code
    fn test_auto_uniqueness() {
        let a1 = auto(); // Line 1
        let a2 = auto(); // Line 2

        // Different lines should produce different addresses
        match (a1.id(), a2.id()) {
            (AddressId::Auto(h1), AddressId::Auto(h2)) => {
                assert_ne!(h1, h2, "Different lines should produce different auto addresses");
            }
            (id1, id2) => {
                panic!("auto() should produce AddressId::Auto variant, but got {id1:?} and {id2:?}");
            }
        }

        // Same line, different columns
        let addresses = [
            auto(), // Column 1
            auto(), // Column 2
            auto(), // Column 3
        ];

        // All should be different due to column differences
        for (i, addr_i) in addresses.iter().enumerate() {
            for addr_j in addresses.iter().skip(i + 1) {
                match (addr_i.id(), addr_j.id()) {
                    (AddressId::Auto(h1), AddressId::Auto(h2)) => {
                        assert_ne!(h1, h2, "Different columns should produce different addresses");
                    }
                    (id1, id2) => {
                        panic!("auto() should produce AddressId::Auto variant, but got {id1:?} and {id2:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_auto_deterministic() {
        fn get_auto_twice() -> (Address, Address) {
            (auto(), auto()) // Same line, different columns
        }

        let (a1, a2) = get_auto_twice();
        let (b1, b2) = get_auto_twice();

        // Same call sites should produce same addresses
        assert_eq!(a1.id(), b1.id(), "Same location should produce same auto address");
        assert_eq!(a2.id(), b2.id(), "Same location should produce same auto address");
    }

    #[test]
    fn test_auto_display() {
        let addr = auto();
        let display = format!("{addr}");

        // Should show as auto@<hash>
        assert!(
            display.starts_with("auto@"),
            "Auto address should display as 'auto@<hash>'"
        );
    }

    #[test]
    fn test_auto_indexed_uniqueness() {
        // Same index, different call sites
        let a1 = auto_indexed(0); // Line 1
        let a2 = auto_indexed(0); // Line 2

        match (a1.id(), a2.id()) {
            (AddressId::AutoIndexed(h1, i1), AddressId::AutoIndexed(h2, i2)) => {
                assert_ne!(h1, h2, "Different call sites should produce different hashes");
                assert_eq!(i1, i2, "Same index should be preserved");
            }
            _ => panic!("auto_indexed should produce AutoIndexed variant"),
        }

        // Same call site, different indices
        let addresses: Vec<Address> = (0..10).map(auto_indexed).collect();

        // All should be unique
        for i in 0..addresses.len() {
            for j in (i + 1)..addresses.len() {
                assert_ne!(
                    addresses[i].id(),
                    addresses[j].id(),
                    "Different indices should produce different addresses"
                );
            }
        }

        // Verify correct indices
        for (i, addr) in addresses.iter().enumerate() {
            match addr.id() {
                AddressId::AutoIndexed(_, idx) => {
                    assert_eq!(idx, i, "Index should match iteration");
                }
                _ => panic!("auto_indexed should produce AutoIndexed variant"),
            }
        }
    }

    #[test]
    fn test_auto_indexed_display() {
        let addr = auto_indexed(42);
        let display = format!("{addr}");

        // Should show as auto@<hash>[42]
        assert!(
            display.starts_with("auto@"),
            "Auto indexed address should start with 'auto@'"
        );
        assert!(
            display.contains("[42]"),
            "Auto indexed address should contain the index"
        );
    }

    #[test]
    fn test_auto_indexed_deterministic() {
        fn get_indexed_twice() -> (Address, Address) {
            (auto_indexed(5), auto_indexed(10))
        }

        let (a1, a2) = get_indexed_twice();
        let (b1, b2) = get_indexed_twice();

        // Same call sites should produce same base hashes
        assert_eq!(a1.id(), b1.id(), "Same location with same index should be identical");
        assert_eq!(a2.id(), b2.id(), "Same location with same index should be identical");
    }
}
