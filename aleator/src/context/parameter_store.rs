//! Parameter store for injecting values during program execution
//!
//! This is the foundational solution for gradient-based inference.
//! Instead of trying to extract parameters from opaque distributions,
//! we inject known values at sample sites.

use aleator_core::backend::ComputationBackend;
use aleator_core::value::Value;
use std::collections::HashMap;

/// Store for parameter values to inject during execution
#[derive(Debug, Clone)]
pub struct ParameterStore<B: ComputationBackend + Clone> {
    /// Map from parameter address to value
    values: HashMap<String, B::Scalar>,
}

impl<B: ComputationBackend + Clone> ParameterStore<B> {
    /// Create empty store
    pub fn new() -> Self {
        Self { values: HashMap::new() }
    }

    /// Create from parameter names and values
    ///
    /// # Panics
    ///
    /// Panics if the length of names and values don't match.
    pub fn from_values(names: &[String], values: &[B::Scalar]) -> Self {
        assert_eq!(names.len(), values.len(), "Parameter count mismatch");

        let mut store = Self::new();
        for (name, value) in names.iter().zip(values.iter()) {
            store.values.insert(name.clone(), value.clone());
        }
        store
    }

    /// Get value for a parameter
    pub fn get(&self, address: &str) -> Option<B::Scalar> {
        self.values.get(address).cloned()
    }

    /// Check if we have a value for this address
    pub fn contains(&self, address: &str) -> bool {
        self.values.contains_key(address)
    }

    /// Get all parameter names (sorted for consistency)
    pub fn parameter_names(&self) -> Vec<String> {
        let mut names: Vec<_> = self.values.keys().cloned().collect();
        names.sort();
        names
    }
}

impl<B: ComputationBackend + Clone> Default for ParameterStore<B> {
    fn default() -> Self {
        Self::new()
    }
}

/// Store for tensor-valued parameters to inject during execution
#[derive(Debug, Clone)]
pub struct ValueParameterStore<B: ComputationBackend + Clone> {
    /// Map from parameter address to value
    values: HashMap<String, Value<B>>,
}

impl<B: ComputationBackend + Clone> ValueParameterStore<B> {
    /// Create empty store
    pub fn new() -> Self {
        Self { values: HashMap::new() }
    }

    /// Insert a value for a parameter
    pub fn insert_value(&mut self, address: String, value: Value<B>) {
        self.values.insert(address, value);
    }

    /// Get value for a parameter
    pub fn get_value(&self, address: &str) -> Option<Value<B>> {
        self.values.get(address).cloned()
    }

    /// Check if we have a value for this address
    pub fn contains(&self, address: &str) -> bool {
        self.values.contains_key(address)
    }

    /// Get all parameter names (sorted for consistency)
    pub fn parameter_names(&self) -> Vec<String> {
        let mut names: Vec<_> = self.values.keys().cloned().collect();
        names.sort();
        names
    }
}

impl<B: ComputationBackend + Clone> Default for ValueParameterStore<B> {
    fn default() -> Self {
        Self::new()
    }
}

// Add convenience methods to ParameterStore for Value<B> support
impl<B: ComputationBackend + Clone> ParameterStore<B> {
    /// Insert a value (scalar as `Value<B>`)
    ///
    /// For tensor support, use `ValueParameterStore`.
    ///
    /// # Errors
    ///
    /// Returns an error if the value is a tensor.
    pub fn insert_value(&mut self, address: String, value: Value<B>) -> Result<(), String> {
        match value {
            Value::Scalar(s) => {
                self.values.insert(address, s);
                Ok(())
            }
            Value::Tensor { .. } => Err("Tensor values require ValueParameterStore".to_string()),
        }
    }

    /// Get value as `Value<B>`
    pub fn get_value(&self, address: &str) -> Option<Value<B>> {
        self.values.get(address).map(|s| Value::scalar(s.clone()))
    }
}
