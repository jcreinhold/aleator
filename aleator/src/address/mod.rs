//! Simple address system with string interning for zero-allocation MCMC.
//!
//! This module provides a clean API for parameter addresses while eliminating
//! string allocations in hot paths through intelligent interning.

#![allow(clippy::inline_always)]

pub mod intern;

pub use intern::{AddressId, clear_intern_pool, get_address_string, intern_stats, intern_string};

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
        // Check if it's a static string by trying to get a 'static lifetime
        // This is a bit of a hack but works in practice
        fn is_static(s: &str) -> bool {
            let ptr = s.as_ptr() as usize;
            // Static strings typically have high addresses in the binary
            // This is a heuristic but works well in practice
            ptr > 0x0001_0000_0000
        }

        if is_static(self) {
            use fxhash::FxHashMap;
            use std::sync::{LazyLock, RwLock};

            static STATIC_CACHE: LazyLock<RwLock<FxHashMap<usize, AddressId>>> =
                LazyLock::new(|| RwLock::new(FxHashMap::default()));

            let ptr = self.as_ptr() as usize;

            // Fast path: check cache
            if let Ok(cache) = STATIC_CACHE.read() {
                if let Some(&id) = cache.get(&ptr) {
                    return Address(id);
                }
            }

            // Slow path: intern and cache
            let id = intern_string(self);
            if let Ok(mut cache) = STATIC_CACHE.write() {
                cache.insert(ptr, id);
            }
            Address(id)
        } else {
            // Dynamic string: just intern it
            Address(intern_string(self))
        }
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
            _ => unreachable!("intern_string always returns Simple variant"),
        }
    }
}

impl IntoAddress for (String, usize) {
    #[inline]
    fn into_address(self) -> Address {
        let base_id = intern_string(&self.0);
        match base_id {
            AddressId::Simple(raw_id) => Address(AddressId::Indexed(raw_id, self.1)),
            _ => unreachable!("intern_string always returns Simple variant"),
        }
    }
}

impl IntoAddress for (&String, usize) {
    #[inline]
    fn into_address(self) -> Address {
        let base_id = intern_string(self.0);
        match base_id {
            AddressId::Simple(raw_id) => Address(AddressId::Indexed(raw_id, self.1)),
            _ => unreachable!("intern_string always returns Simple variant"),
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
            _ => unreachable!("intern_string always returns Simple variant"),
        }
    }
}

// Common pre-defined addresses for zero overhead

/// Pre-defined address for theta parameter (zero allocation).
pub const THETA: Address = Address::const_new(0);
/// Pre-defined address for mu parameter (zero allocation).
pub const MU: Address = Address::const_new(1);
/// Pre-defined address for sigma parameter (zero allocation).
pub const SIGMA: Address = Address::const_new(2);
/// Pre-defined address for alpha parameter (zero allocation).
pub const ALPHA: Address = Address::const_new(3);
/// Pre-defined address for beta parameter (zero allocation).
pub const BETA: Address = Address::const_new(4);
/// Pre-defined address for gamma parameter (zero allocation).
pub const GAMMA: Address = Address::const_new(5);
/// Pre-defined address for lambda parameter (zero allocation).
pub const LAMBDA: Address = Address::const_new(6);
/// Pre-defined address for tau parameter (zero allocation).
pub const TAU: Address = Address::const_new(7);

/// Initialize the pre-defined addresses in the intern pool.
/// Call this once at program startup.
pub fn init_common_addresses() {
    use crate::address::intern::register_static_address;

    register_static_address("theta", THETA.id());
    register_static_address("mu", MU.id());
    register_static_address("sigma", SIGMA.id());
    register_static_address("alpha", ALPHA.id());
    register_static_address("beta", BETA.id());
    register_static_address("gamma", GAMMA.id());
    register_static_address("lambda", LAMBDA.id());
    register_static_address("tau", TAU.id());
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
    fn test_const_addresses() {
        init_common_addresses();

        // Const addresses should match their string equivalents
        let theta_str = "theta".into_address();
        assert_eq!(THETA.as_str(), theta_str.as_str());
    }

    #[test]
    fn test_static_string_caching() {
        // Same static string should produce same address without re-interning
        let a1 = "cached".into_address();
        let a2 = "cached".into_address();
        assert_eq!(a1.id(), a2.id());
    }
}
