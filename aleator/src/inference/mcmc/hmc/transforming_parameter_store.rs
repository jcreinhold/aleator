//! Transforming parameter store for HMC with autodiff support.
//!
//! This module provides a specialized wrapper around ParameterStore that applies
//! differentiable transforms when retrieving parameters. This is specifically designed
//! for HMC sampling with constrained parameters using Burn's autodiff backend.

use crate::context::ParameterStore;
use aleator_core::backend::burn::{BurnBackend, BurnScalar};
use burn::tensor::backend::AutodiffBackend;
use std::collections::HashMap;

// Import the differentiable transforms from the public exports
use super::transforms::{DifferentiableLog, DifferentiableLogit, DifferentiableTransform};

/// A parameter store wrapper that applies transforms when retrieving parameters.
///
/// This is specifically for HMC with autodiff - it wraps the existing `ParameterStore`
/// and adds transform functionality without modifying the core infrastructure.
///
/// # Key Design Decisions
///
/// - Parameters are stored in unconstrained space for HMC efficiency
/// - Transforms are applied on retrieval to convert to constrained space
/// - All transforms stay within Burn's computational graph for gradients
/// - The underlying `ParameterStore` remains unchanged and generic
pub struct TransformingParameterStore<B: AutodiffBackend> {
    /// The underlying parameter store
    inner: ParameterStore<BurnBackend<B>>,
    /// Transforms for each parameter (parameter is stored in unconstrained space)
    transforms: HashMap<String, Box<dyn DifferentiableTransform<B>>>,
}

impl<B: AutodiffBackend> TransformingParameterStore<B> {
    /// Create a new transforming parameter store
    pub fn new(
        inner: ParameterStore<BurnBackend<B>>,
        transforms: HashMap<String, Box<dyn DifferentiableTransform<B>>>,
    ) -> Self {
        Self { inner, transforms }
    }

    /// Create from parameter values with transforms
    ///
    /// # Panics
    ///
    /// Panics if the length of names and values don't match.
    pub fn from_values_with_transforms(
        names: &[String],
        values: &[BurnScalar<B>],
        transforms: HashMap<String, Box<dyn DifferentiableTransform<B>>>,
    ) -> Self {
        let inner = ParameterStore::from_values(names, values);
        Self::new(inner, transforms)
    }

    /// Create with gradient tracking and transforms
    ///
    /// # Panics
    ///
    /// Panics if the lengths don't match.
    pub fn with_gradient_tracking(
        names: &[String],
        values: &[BurnScalar<B>],
        tracked: &[BurnScalar<B>],
        transforms: HashMap<String, Box<dyn DifferentiableTransform<B>>>,
    ) -> Self {
        let inner = ParameterStore::with_gradient_tracking(names, values, tracked);
        Self::new(inner, transforms)
    }

    /// Get parameter, applying inverse transform if it exists
    ///
    /// Parameters are stored in unconstrained space for HMC.
    /// This method retrieves the parameter and transforms it to constrained space.
    pub fn get(&self, address: &str) -> Option<BurnScalar<B>> {
        self.inner.get(address).map(|param| {
            if let Some(transform) = self.transforms.get(address) {
                // Parameter is in unconstrained space, transform to constrained
                transform.inverse_transform(param)
            } else {
                // No transform, return as-is
                param
            }
        })
    }

    /// Set gradient mode on the underlying store
    pub fn set_gradient_mode(&mut self, enabled: bool) {
        self.inner.set_gradient_mode(enabled);
    }

    /// Check if gradient mode is enabled
    pub const fn gradient_mode(&self) -> bool {
        self.inner.gradient_mode()
    }

    /// Get all parameter names from the underlying store
    pub fn parameter_names(&self) -> Vec<String> {
        self.inner.parameter_names()
    }

    /// Check if we have a value for this address
    pub fn contains(&self, address: &str) -> bool {
        self.inner.contains(address)
    }

    /// Convert to a Context-compatible `ParameterStore`
    ///
    /// This creates a new `ParameterStore` with transformed values.
    /// Used when we need to pass to `Context::with_parameters`.
    ///
    /// # Note
    ///
    /// This method reconstructs a `ParameterStore` with values in constrained space,
    /// which is necessary for Context compatibility. In gradient mode, both the
    /// values and tracked parameters are transformed.
    pub fn to_parameter_store(&self) -> ParameterStore<BurnBackend<B>> {
        let names = self.parameter_names();

        // For gradient mode, we need to transform the tracked parameters
        if self.gradient_mode() {
            let mut transformed_values = Vec::new();
            let mut transformed_tracked = Vec::new();

            for name in &names {
                if let Some(value) = self.get(name) {
                    transformed_values.push(value.clone());
                    transformed_tracked.push(value);
                }
            }

            ParameterStore::with_gradient_tracking(&names, &transformed_values, &transformed_tracked)
        } else {
            // Non-gradient mode: just copy the values
            let values: Vec<_> = names.iter().filter_map(|name| self.get(name)).collect();

            ParameterStore::from_values(&names, &values)
        }
    }

    /// Get the underlying parameter store (for direct access when needed)
    pub const fn inner(&self) -> &ParameterStore<BurnBackend<B>> {
        &self.inner
    }

    /// Get mutable access to the underlying parameter store
    pub const fn inner_mut(&mut self) -> &mut ParameterStore<BurnBackend<B>> {
        &mut self.inner
    }
}

/// Create transform map based on distribution types
///
/// This helper function creates appropriate transforms for common distribution types:
/// - Beta, Bernoulli, Binomial -> Logit transform (for (0,1) constraint)
/// - Gamma, Exponential, `ChiSquared`, `InverseGamma` -> Log transform (for positive constraint)
/// - Others -> Identity transform (no constraint)
pub fn create_transform_map<B: AutodiffBackend>(
    param_names: &[String],
    distribution_types: &[String],
) -> HashMap<String, Box<dyn DifferentiableTransform<B>>> {
    param_names
        .iter()
        .zip(distribution_types.iter())
        .filter_map(|(name, dist_type)| {
            let transform: Box<dyn DifferentiableTransform<B>> = match dist_type.as_str() {
                "Beta" | "Bernoulli" | "Binomial" => Box::new(DifferentiableLogit),
                "Gamma" | "Exponential" | "ChiSquared" | "InverseGamma" => Box::new(DifferentiableLog),
                _ => return None, // No transform needed (identity)
            };
            Some((name.clone(), transform))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::transforms::DifferentiableIdentity;
    use super::*;
    use aleator_core::backend::ComputationBackend;
    use burn::prelude::Backend;
    use burn::tensor::Tensor;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;

    type TestBackend = Autodiff<NdArray<f64>>;
    type TestBurnBackend = BurnBackend<TestBackend>;

    #[test]
    fn test_transforming_store_applies_transforms() {
        // Create parameters in unconstrained space
        let unconstrained_value = 1.5; // Will be sigmoid(1.5) ≈ 0.818 in constrained space
        let param =
            Tensor::<TestBackend, 1>::from_floats([unconstrained_value], &<TestBackend as Backend>::Device::default())
                .require_grad();
        let param_scalar = BurnScalar::new(param);

        // Create base parameter store with gradient tracking
        let names = vec!["beta_param".to_string()];
        let values = vec![param_scalar.clone()];
        let tracked = vec![param_scalar.clone()];
        let base_store = ParameterStore::with_gradient_tracking(&names, &values, &tracked);

        // Create transform map
        let mut transforms: HashMap<String, Box<dyn DifferentiableTransform<TestBackend>>> = HashMap::new();
        transforms.insert("beta_param".to_string(), Box::new(DifferentiableLogit));

        // Create transforming store
        let mut trans_store = TransformingParameterStore::new(base_store, transforms);
        trans_store.set_gradient_mode(true);

        // Retrieve parameter - should apply inverse transform
        let retrieved = trans_store.get("beta_param").unwrap();
        let value = <TestBurnBackend as ComputationBackend>::to_f64(&retrieved);

        // Check that value is in (0,1) as expected for Beta
        assert!(value > 0.0 && value < 1.0);
        assert!((value - 0.818).abs() < 0.01); // sigmoid(1.5) ≈ 0.818

        // Check that gradients still flow
        let grads = retrieved.tensor().backward();
        let grad = param_scalar.tensor().grad(&grads);
        assert!(grad.is_some());
    }

    #[test]
    fn test_create_transform_map() {
        let param_names = vec![
            "beta_param".to_string(),
            "gamma_param".to_string(),
            "normal_param".to_string(),
        ];
        let dist_types = vec!["Beta".to_string(), "Gamma".to_string(), "Normal".to_string()];

        let transforms = create_transform_map::<TestBackend>(&param_names, &dist_types);

        // Should have transforms for Beta and Gamma, but not Normal
        assert!(transforms.contains_key("beta_param"));
        assert!(transforms.contains_key("gamma_param"));
        assert!(!transforms.contains_key("normal_param"));
    }

    #[test]
    fn test_gradient_mode_switching() {
        // Create base store with different values for regular and tracked
        let names = vec!["x".to_string()];
        let regular_value = Tensor::<TestBackend, 1>::from_floats([1.0], &<TestBackend as Backend>::Device::default());
        let tracked_value =
            Tensor::<TestBackend, 1>::from_floats([2.0], &<TestBackend as Backend>::Device::default()).require_grad();

        let regular_scalar = BurnScalar::new(regular_value);
        let tracked_scalar = BurnScalar::new(tracked_value);

        let base_store = ParameterStore::with_gradient_tracking(&names, &[regular_scalar], &[tracked_scalar]);

        // Create transforming store with identity transform
        let mut transforms: HashMap<String, Box<dyn DifferentiableTransform<TestBackend>>> = HashMap::new();
        transforms.insert("x".to_string(), Box::new(DifferentiableIdentity));

        let mut trans_store = TransformingParameterStore::new(base_store, transforms);

        // Test gradient mode off
        trans_store.set_gradient_mode(false);
        let value = trans_store.get("x").unwrap();
        assert!((<TestBurnBackend as ComputationBackend>::to_f64(&value) - 1.0).abs() < 1e-10);

        // Test gradient mode on
        trans_store.set_gradient_mode(true);
        let value = trans_store.get("x").unwrap();
        assert!((<TestBurnBackend as ComputationBackend>::to_f64(&value) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_to_parameter_store_conversion() {
        // Create parameters with logit transform
        let unconstrained = Tensor::<TestBackend, 1>::from_floats([0.0], &<TestBackend as Backend>::Device::default());
        let param_scalar = BurnScalar::new(unconstrained);

        let names = vec!["prob".to_string()];
        let base_store = ParameterStore::from_values(&names, &[param_scalar]);

        let mut transforms: HashMap<String, Box<dyn DifferentiableTransform<TestBackend>>> = HashMap::new();
        transforms.insert("prob".to_string(), Box::new(DifferentiableLogit));

        let trans_store = TransformingParameterStore::new(base_store, transforms);

        // Convert to parameter store
        let converted = trans_store.to_parameter_store();

        // The converted store should have transformed values
        let value = converted.get("prob").unwrap();
        let prob = <TestBurnBackend as ComputationBackend>::to_f64(&value);

        // sigmoid(0.0) = 0.5
        assert!((prob - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_parameter_names_and_contains() {
        let names = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let values: Vec<_> = names
            .iter()
            .map(|_| {
                BurnScalar::new(Tensor::<TestBackend, 1>::from_floats(
                    [1.0],
                    &<TestBackend as Backend>::Device::default(),
                ))
            })
            .collect();

        let base_store = ParameterStore::from_values(&names, &values);
        let trans_store = TransformingParameterStore::new(base_store, HashMap::new());

        // Check parameter names
        let retrieved_names = trans_store.parameter_names();
        assert_eq!(retrieved_names, names);

        // Check contains
        assert!(trans_store.contains("a"));
        assert!(trans_store.contains("b"));
        assert!(trans_store.contains("c"));
        assert!(!trans_store.contains("d"));
    }

    #[test]
    fn test_multiple_transforms() {
        // Create multiple parameters with different transforms
        let names = vec!["beta".to_string(), "gamma".to_string(), "normal".to_string()];

        // Values in unconstrained space
        let beta_unconstrained = 0.0; // sigmoid(0) = 0.5
        let gamma_unconstrained = 1.0; // exp(1) ≈ 2.718
        let normal_unconstrained = -2.0; // identity(-2) = -2

        let values: Vec<_> = [beta_unconstrained, gamma_unconstrained, normal_unconstrained]
            .iter()
            .map(|&v| {
                BurnScalar::new(Tensor::<TestBackend, 1>::from_floats(
                    [v],
                    &<TestBackend as Backend>::Device::default(),
                ))
            })
            .collect();

        let base_store = ParameterStore::from_values(&names, &values);

        // Create transforms
        let mut transforms: HashMap<String, Box<dyn DifferentiableTransform<TestBackend>>> = HashMap::new();
        transforms.insert("beta".to_string(), Box::new(DifferentiableLogit));
        transforms.insert("gamma".to_string(), Box::new(DifferentiableLog));
        // No transform for normal (identity)

        let trans_store = TransformingParameterStore::new(base_store, transforms);

        // Check transformed values
        let beta = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("beta").unwrap());
        let gamma = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("gamma").unwrap());
        let normal = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("normal").unwrap());

        assert!((beta - 0.5).abs() < 1e-10); // sigmoid(0) = 0.5
        assert!((gamma - std::f64::consts::E).abs() < 1e-6); // exp(1) ≈ 2.718
        assert!((normal - (-2.0)).abs() < 1e-10); // identity(-2) = -2
    }
}
