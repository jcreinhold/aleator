//! Parameter store for injecting values into probabilistic programs.

use aleator_core::backend::ComputeBackend;
use std::collections::HashMap;

/// Store for parameter values indexed by address.
#[derive(Debug, Clone)]
pub struct ParameterStore<B: ComputeBackend> {
    /// Stored parameter values as tensors.
    pub(crate) values: HashMap<String, B::Tensor>,
}

impl<B: ComputeBackend> ParameterStore<B> {
    /// Create a new empty parameter store.
    pub fn new() -> Self {
        Self {
            values: HashMap::new(),
        }
    }

    /// Insert a parameter value.
    pub fn insert(&mut self, address: impl Into<String>, value: B::Tensor) {
        self.values.insert(address.into(), value);
    }

    /// Get a parameter value.
    pub fn get(&self, address: &str) -> Option<&B::Tensor> {
        self.values.get(address)
    }

    /// Check if a parameter exists.
    pub fn contains(&self, address: &str) -> bool {
        self.values.contains_key(address)
    }

    /// Get all parameter names (sorted for consistency).
    pub fn parameter_names(&self) -> Vec<String> {
        let mut names: Vec<_> = self.values.keys().cloned().collect();
        names.sort();
        names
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

impl<B: ComputeBackend> Default for ParameterStore<B> {
    fn default() -> Self {
        Self::new()
    }
}
