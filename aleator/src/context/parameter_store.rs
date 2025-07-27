//! Parameter store for injecting values into probabilistic programs.

use crate::address::{Address, AddressId, intern_address};
use fxhash::FxHashMap;

/// Store for parameter values indexed by address.
///
/// Uses the optimized address interning system for fast lookups during inference.
/// This allows injecting specific values at sample sites for inference algorithms
/// that need parameter control.
#[derive(Debug, Clone)]
pub struct ParameterStore {
    /// Stored parameter values indexed by interned address IDs.
    /// Uses `FxHashMap` and `AddressId` for optimal performance.
    values: FxHashMap<AddressId, f64>,
}

impl ParameterStore {
    /// Create a new empty parameter store.
    pub fn new() -> Self {
        Self {
            values: FxHashMap::default(),
        }
    }

    /// Insert a parameter value by address.
    ///
    /// Automatically interns the address for optimal performance.
    pub fn insert(&mut self, address: &Address, value: f64) {
        let address_id = intern_address(address);
        self.values.insert(address_id, value);
    }

    /// Get a parameter value by address.
    ///
    /// Uses fast interned address lookup.
    pub fn get(&self, address: &Address) -> Option<f64> {
        let address_id = intern_address(address);
        self.values.get(&address_id).copied()
    }

    /// Check if a parameter exists.
    pub fn contains(&self, address: &Address) -> bool {
        let address_id = intern_address(address);
        self.values.contains_key(&address_id)
    }

    /// Get the number of parameters.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl Default for ParameterStore {
    fn default() -> Self {
        Self::new()
    }
}
