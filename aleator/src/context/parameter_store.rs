//! Parameter store for injecting values into probabilistic programs.

use std::collections::HashMap;

/// Store for parameter values indexed by address.
///
/// This allows injecting specific values at sample sites for
/// inference algorithms that need parameter control.
#[derive(Debug, Clone)]
pub struct ParameterStore {
    /// Stored parameter values.
    values: HashMap<String, f64>,
}

impl ParameterStore {
    /// Create a new empty parameter store.
    pub fn new() -> Self {
        Self { values: HashMap::new() }
    }

    /// Create from a `HashMap`.
    pub const fn from_map(values: HashMap<String, f64>) -> Self {
        Self { values }
    }

    /// Insert a parameter value.
    pub fn insert(&mut self, address: impl Into<String>, value: f64) {
        self.values.insert(address.into(), value);
    }

    /// Get a parameter value.
    pub fn get(&self, address: &str) -> Option<f64> {
        self.values.get(address).copied()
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

    /// Get inner `HashMap`.
    pub fn into_inner(self) -> HashMap<String, f64> {
        self.values
    }

    /// Get reference to inner `HashMap`.
    pub const fn as_map(&self) -> &HashMap<String, f64> {
        &self.values
    }
}

impl Default for ParameterStore {
    fn default() -> Self {
        Self::new()
    }
}

impl From<HashMap<String, f64>> for ParameterStore {
    fn from(values: HashMap<String, f64>) -> Self {
        Self { values }
    }
}
