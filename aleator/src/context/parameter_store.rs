//! Parameter store for injecting values during program execution with gradient tracking support.
//!
//! This module provides a parameter store that can maintain both regular parameter values
//! and gradient-tracked parameters for automatic differentiation. Users who don't need
//! gradients can simply ignore the gradient-related methods.

use aleator_core::backend::ComputationBackend;
use aleator_core::value::Value;
use std::collections::HashMap;

/// Store for parameter values to inject during execution with optional gradient tracking.
///
/// This store maintains two sets of parameters:
/// 1. Regular parameter values for normal execution
/// 2. Gradient-tracked parameters for autodiff computation
///
/// When gradient mode is enabled, the store returns gradient-tracked parameters
/// that preserve the computational graph for automatic differentiation.
///
/// Users who don't need gradients can simply:
/// - Not set any gradient-tracked parameters (just use regular values)
/// - Keep gradient mode disabled (which is the default)
/// - Ignore any gradient-related methods
#[derive(Debug, Clone)]
pub struct ParameterStore<B: ComputationBackend + Clone> {
    /// Parameter values for normal execution
    values: HashMap<String, B::Scalar>,
    /// Gradient-tracked parameters for autodiff
    tracked_params: HashMap<String, B::Scalar>,
    /// Whether to return gradient-tracked parameters
    gradient_mode: bool,
}

impl<B: ComputationBackend + Clone> ParameterStore<B> {
    /// Create empty store
    pub fn new() -> Self {
        Self {
            values: HashMap::new(),
            tracked_params: HashMap::new(),
            gradient_mode: false,
        }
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

    /// Create with both regular and gradient-tracked values
    ///
    /// # Panics
    ///
    /// Panics if the lengths don't match.
    pub fn with_gradient_tracking(names: &[String], values: &[B::Scalar], tracked_values: &[B::Scalar]) -> Self {
        assert_eq!(names.len(), values.len(), "Parameter count mismatch");
        assert_eq!(names.len(), tracked_values.len(), "Tracked parameter count mismatch");

        let mut store = Self::new();
        for (name, value) in names.iter().zip(values.iter()) {
            store.values.insert(name.clone(), value.clone());
        }
        for (name, value) in names.iter().zip(tracked_values.iter()) {
            store.tracked_params.insert(name.clone(), value.clone());
        }
        store
    }

    /// Set a parameter value
    pub fn set(&mut self, name: String, value: B::Scalar) {
        self.values.insert(name, value);
    }

    /// Set a gradient-tracked parameter
    pub fn set_tracked(&mut self, name: String, value: B::Scalar) {
        self.tracked_params.insert(name, value);
    }

    /// Set gradient mode
    ///
    /// When gradient mode is enabled, `get()` returns gradient-tracked parameters.
    /// When disabled, it returns regular parameter values.
    #[allow(clippy::missing_const_for_fn)]
    pub fn set_gradient_mode(&mut self, enabled: bool) {
        self.gradient_mode = enabled;
    }

    /// Check if gradient mode is enabled
    pub const fn gradient_mode(&self) -> bool {
        self.gradient_mode
    }

    /// Get value for a parameter
    ///
    /// Returns gradient-tracked parameter if gradient mode is enabled and available,
    /// otherwise returns regular parameter value.
    pub fn get(&self, address: &str) -> Option<B::Scalar> {
        if self.gradient_mode {
            // Try to get gradient-tracked parameter first
            if let Some(tracked) = self.tracked_params.get(address) {
                return Some(tracked.clone());
            }
        }

        // Fall back to regular parameter value
        self.values.get(address).cloned()
    }

    /// Check if we have a value for this address
    pub fn contains(&self, address: &str) -> bool {
        self.values.contains_key(address) || self.tracked_params.contains_key(address)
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
        self.get(address).map(|s| Value::scalar(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::NativeBackend;

    #[test]
    fn test_parameter_store_basic() {
        let mut store = ParameterStore::<NativeBackend>::new();

        // Set regular parameter
        store.set("x".to_string(), NativeBackend::from_f64(1.0));

        // Should return regular parameter when gradient mode is off
        assert!((NativeBackend::to_f64(&store.get("x").unwrap()) - 1.0).abs() < f64::EPSILON);

        // Set gradient-tracked parameter
        store.set_tracked("x".to_string(), NativeBackend::from_f64(2.0));

        // Should still return regular parameter when gradient mode is off
        assert!((NativeBackend::to_f64(&store.get("x").unwrap()) - 1.0).abs() < f64::EPSILON);

        // Enable gradient mode
        store.set_gradient_mode(true);

        // Should now return gradient-tracked parameter
        assert!((NativeBackend::to_f64(&store.get("x").unwrap()) - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_from_values_backward_compatibility() {
        let names = vec!["x".to_string(), "y".to_string()];
        let values = vec![NativeBackend::from_f64(1.0), NativeBackend::from_f64(2.0)];

        let store = ParameterStore::<NativeBackend>::from_values(&names, &values);

        assert!((NativeBackend::to_f64(&store.get("x").unwrap()) - 1.0).abs() < f64::EPSILON);
        assert!((NativeBackend::to_f64(&store.get("y").unwrap()) - 2.0).abs() < f64::EPSILON);
        assert_eq!(store.parameter_names().len(), 2);
        assert!(!store.gradient_mode()); // Should be disabled by default
    }

    #[test]
    fn test_with_gradient_tracking() {
        let names = vec!["x".to_string()];
        let values = vec![NativeBackend::from_f64(1.0)];
        let tracked_values = vec![NativeBackend::from_f64(2.0)];

        let mut store = ParameterStore::<NativeBackend>::with_gradient_tracking(&names, &values, &tracked_values);

        // Regular mode returns regular value
        assert!((NativeBackend::to_f64(&store.get("x").unwrap()) - 1.0).abs() < f64::EPSILON);

        // Gradient mode returns tracked value
        store.set_gradient_mode(true);
        assert!((NativeBackend::to_f64(&store.get("x").unwrap()) - 2.0).abs() < f64::EPSILON);
    }
}
