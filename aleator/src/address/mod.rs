//! Simple address system with string interning for zero-allocation MCMC.
//!
//! This module provides a clean API for parameter addresses while eliminating
//! string allocations in hot paths through intelligent interning.

#![allow(clippy::inline_always)]

pub mod encoding;
pub mod intern;

// Note: encoding functions are deprecated - we no longer use bijective encoding
pub use intern::{
    AddressId, clear_intern_pool, get_address_string, intern_stats, intern_string, register_static_address,
};

use std::fmt;

/// Address for identifying parameters in probabilistic models.
///
/// Internally uses string interning to eliminate allocation overhead
/// in hot paths while maintaining a simple API.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Address(AddressId);

impl Address {
    /// Get the internal ID for `HashMap` operations.
    #[inline]
    pub const fn id(&self) -> AddressId {
        self.0
    }

    /// Get the string representation for debugging.
    /// This allocates a string by looking up the interned value.
    pub fn as_str(&self) -> String {
        get_address_string(self.0).unwrap_or_else(|| "<invalid address>".to_string())
    }

    /// Create a const address at compile time.
    /// This bypasses interning for ultimate performance.
    ///
    /// # Example
    /// ```ignore
    /// use aleator::Address;
    ///
    /// // Define at compile time
    /// const THETA: Address = Address::const_new(0);
    ///
    /// // Use in hot path with zero overhead
    /// ctx.sample(THETA, &dist)?;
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
            AddressId::Simple(raw_id) => Address(AddressId::Indexed(raw_id, self.1)),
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
        }
    }
}

#[cfg(test)]
mod tests {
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
}
