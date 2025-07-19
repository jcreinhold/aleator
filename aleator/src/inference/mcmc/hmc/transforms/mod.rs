//! Parameter transformations for constrained spaces.
//!
//! HMC samples in unconstrained space, but many distributions have constrained
//! parameters. This module provides transformations between constrained and
//! unconstrained spaces with proper Jacobian corrections.

mod identity;
mod log;
mod logit;

#[cfg(feature = "burn-backend")]
mod differentiable;

pub use identity::IdentityTransform;
pub use log::LogTransform;
pub use logit::LogitTransform;

#[cfg(feature = "burn-backend")]
pub use differentiable::{DifferentiableIdentity, DifferentiableLog, DifferentiableLogit, DifferentiableTransform};

use aleator_core::backend::ComputationBackend;
use std::collections::HashMap;

/// Trait for bijective transformations between constrained and unconstrained parameter spaces.
///
/// # Mathematical Background
///
/// When transforming from constrained space C to unconstrained space U, we need to
/// adjust the probability density by the Jacobian determinant:
///
/// log p(u) = log p(c) + log |det(∂c/∂u)|
///
/// where c = `inverse_transform(u)`.
pub trait ParameterTransform<B: ComputationBackend>: Send + Sync {
    /// Transform from constrained to unconstrained space.
    ///
    /// # Arguments
    /// * `constrained` - Value in the constrained space
    ///
    /// # Returns
    /// Corresponding value in unconstrained space
    fn transform(&self, constrained: B::Scalar) -> B::Scalar;

    /// Transform from unconstrained to constrained space.
    ///
    /// # Arguments
    /// * `unconstrained` - Value in the unconstrained space
    ///
    /// # Returns
    /// Corresponding value in constrained space
    fn inverse_transform(&self, unconstrained: B::Scalar) -> B::Scalar;

    /// Log absolute determinant of the Jacobian of the inverse transform.
    ///
    /// This is used to correct the log probability:
    /// log p(unconstrained) = log p(constrained) + `log_abs_det_jacobian(unconstrained)`
    ///
    /// # Arguments
    /// * `unconstrained` - Value in the unconstrained space
    ///
    /// # Returns
    /// log |`det(∂inverse_transform/∂unconstrained)`|
    fn log_abs_det_jacobian(&self, unconstrained: B::Scalar) -> B::Scalar;

    /// Check if a value is in the valid constrained domain.
    ///
    /// # Arguments
    /// * `constrained` - Value to check
    ///
    /// # Returns
    /// true if the value is valid, false otherwise
    fn is_valid_constrained(&self, constrained: B::Scalar) -> bool;
}

/// Registry for parameter transforms based on constraint types
pub struct TransformRegistry<B: ComputationBackend> {
    transforms: HashMap<String, Box<dyn ParameterTransform<B>>>,
}

impl<B: ComputationBackend> TransformRegistry<B> {
    /// Create a new transform registry with default transforms
    pub fn new() -> Self {
        let mut transforms = HashMap::new();

        // Register default transforms
        transforms.insert(
            "identity".to_string(),
            Box::new(IdentityTransform) as Box<dyn ParameterTransform<B>>,
        );
        transforms.insert(
            "logit".to_string(),
            Box::new(LogitTransform) as Box<dyn ParameterTransform<B>>,
        );
        transforms.insert(
            "log".to_string(),
            Box::new(LogTransform) as Box<dyn ParameterTransform<B>>,
        );

        Self { transforms }
    }

    /// Get a transform by name
    pub fn get(&self, name: &str) -> Option<&dyn ParameterTransform<B>> {
        self.transforms.get(name).map(std::convert::AsRef::as_ref)
    }

    /// Register a custom transform
    pub fn register(&mut self, name: String, transform: Box<dyn ParameterTransform<B>>) {
        self.transforms.insert(name, transform);
    }
}

impl<B: ComputationBackend> Default for TransformRegistry<B> {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper to determine transform based on distribution type
pub fn transform_for_distribution(distribution_name: &str) -> &'static str {
    match distribution_name {
        "Beta" | "Bernoulli" | "Binomial" => "logit",
        "Gamma" | "Exponential" | "ChiSquared" | "InverseGamma" => "log",
        _ => "identity", // Default to unconstrained
    }
}

/// Composite transform for multiple parameters
pub struct CompositeTransform<B: ComputationBackend> {
    transforms: Vec<Box<dyn ParameterTransform<B>>>,
}

impl<B: ComputationBackend> CompositeTransform<B> {
    /// Create a new composite transform from a vector of transforms
    pub fn new(transforms: Vec<Box<dyn ParameterTransform<B>>>) -> Self {
        Self { transforms }
    }

    /// Transform a vector of parameters
    pub fn transform_vector(&self, constrained: &[B::Scalar]) -> Vec<B::Scalar> {
        constrained
            .iter()
            .zip(&self.transforms)
            .map(|(value, transform)| transform.transform(value.clone()))
            .collect()
    }

    /// Inverse transform a vector of parameters
    pub fn inverse_transform_vector(&self, unconstrained: &[B::Scalar]) -> Vec<B::Scalar> {
        unconstrained
            .iter()
            .zip(&self.transforms)
            .map(|(value, transform)| transform.inverse_transform(value.clone()))
            .collect()
    }

    /// Total log Jacobian for all parameters
    pub fn log_abs_det_jacobian_vector(&self, unconstrained: &[B::Scalar]) -> B::Scalar {
        let mut total = B::from_f64(0.0);
        for (value, transform) in unconstrained.iter().zip(&self.transforms) {
            let log_jac = transform.log_abs_det_jacobian(value.clone());
            total = B::add(&total, &log_jac);
        }
        total
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;
    use aleator_core::backend::SimpleBackend;
    use approx::assert_relative_eq;

    #[test]
    fn test_transform_registry() {
        let registry = TransformRegistry::<SimpleBackend>::new();

        // Check default transforms are registered
        assert!(registry.get("identity").is_some());
        assert!(registry.get("logit").is_some());
        assert!(registry.get("log").is_some());
        assert!(registry.get("unknown").is_none());
    }

    #[test]
    fn test_distribution_mapping() {
        assert_eq!(transform_for_distribution("Beta"), "logit");
        assert_eq!(transform_for_distribution("Bernoulli"), "logit");
        assert_eq!(transform_for_distribution("Gamma"), "log");
        assert_eq!(transform_for_distribution("Exponential"), "log");
        assert_eq!(transform_for_distribution("Normal"), "identity");
        assert_eq!(transform_for_distribution("StudentT"), "identity");
        assert_eq!(transform_for_distribution("Unknown"), "identity");
    }

    #[test]
    fn test_composite_transform() {
        let transforms: Vec<Box<dyn ParameterTransform<SimpleBackend>>> = vec![
            Box::new(LogitTransform),    // For Beta parameter
            Box::new(LogTransform),      // For Gamma parameter
            Box::new(IdentityTransform), // For Normal parameter
        ];

        let composite = CompositeTransform::new(transforms);

        // Test with constrained values
        let constrained = vec![
            SimpleBackend::from_f64(0.7),  // Beta param
            SimpleBackend::from_f64(2.0),  // Gamma param
            SimpleBackend::from_f64(-1.5), // Normal param
        ];

        let unconstrained = composite.transform_vector(&constrained);
        let back = composite.inverse_transform_vector(&unconstrained);

        // Check roundtrip
        for (original, recovered) in constrained.iter().zip(back.iter()) {
            assert_relative_eq!(
                SimpleBackend::to_f64(original),
                SimpleBackend::to_f64(recovered),
                epsilon = 1e-10,
                max_relative = 1e-10
            );
        }
    }

    #[test]
    fn test_composite_jacobian() {
        let transforms: Vec<Box<dyn ParameterTransform<SimpleBackend>>> =
            vec![Box::new(IdentityTransform), Box::new(LogTransform)];

        let composite = CompositeTransform::new(transforms);

        // Test unconstrained values
        let unconstrained = vec![
            SimpleBackend::from_f64(0.5), // Identity: jacobian = 0
            SimpleBackend::from_f64(2.0), // Log: jacobian = 2.0
        ];

        let total_log_jac = composite.log_abs_det_jacobian_vector(&unconstrained);

        // Total should be 0 + 2.0 = 2.0
        assert_relative_eq!(SimpleBackend::to_f64(&total_log_jac), 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_custom_transform_registration() {
        let mut registry = TransformRegistry::<SimpleBackend>::new();

        // Register a custom transform (using IdentityTransform as placeholder)
        registry.register("custom".to_string(), Box::new(IdentityTransform));

        assert!(registry.get("custom").is_some());
    }
}
