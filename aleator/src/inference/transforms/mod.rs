//! Parameter transformations for constrained spaces.
//!
//! Many MCMC algorithms (HMC, NUTS, Metropolis-Hastings) benefit from sampling
//! in unconstrained space. This module provides transformations between constrained
//! and unconstrained spaces with proper Jacobian corrections.
//!
//! All transformations work directly with f64 values for optimal performance.

mod identity;
mod log;
mod logit;

pub use identity::IdentityTransform;
pub use log::LogTransform;
pub use logit::LogitTransform;

use fxhash::FxHashMap;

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
pub trait ParameterTransform: Send + Sync {
    /// Transform from constrained to unconstrained space.
    ///
    /// # Arguments
    /// * `constrained` - Value in the constrained space
    ///
    /// # Returns
    /// Corresponding value in unconstrained space
    fn transform(&self, constrained: f64) -> f64;

    /// Transform from unconstrained to constrained space.
    ///
    /// # Arguments
    /// * `unconstrained` - Value in the unconstrained space
    ///
    /// # Returns
    /// Corresponding value in constrained space
    fn inverse_transform(&self, unconstrained: f64) -> f64;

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
    fn log_abs_det_jacobian(&self, unconstrained: f64) -> f64;

    /// Check if a value is in the valid constrained domain.
    ///
    /// # Arguments
    /// * `constrained` - Value to check
    ///
    /// # Returns
    /// true if the value is valid, false otherwise
    fn is_valid_constrained(&self, constrained: f64) -> bool;
}

/// Registry for parameter transforms based on constraint types
pub struct TransformRegistry {
    transforms: FxHashMap<String, Box<dyn ParameterTransform>>,
}

impl TransformRegistry {
    /// Create a new transform registry with default transforms
    pub fn new() -> Self {
        let mut transforms = FxHashMap::default();

        // Register default transforms
        transforms.insert(
            "identity".to_string(),
            Box::new(IdentityTransform) as Box<dyn ParameterTransform>,
        );
        transforms.insert(
            "logit".to_string(),
            Box::new(LogitTransform) as Box<dyn ParameterTransform>,
        );
        transforms.insert("log".to_string(), Box::new(LogTransform) as Box<dyn ParameterTransform>);

        Self { transforms }
    }

    /// Get a transform by name
    pub fn get(&self, name: &str) -> Option<&dyn ParameterTransform> {
        self.transforms.get(name).map(std::convert::AsRef::as_ref)
    }

    /// Register a custom transform
    pub fn register(&mut self, name: String, transform: Box<dyn ParameterTransform>) {
        self.transforms.insert(name, transform);
    }
}

impl Default for TransformRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper to determine transform based on distribution type
pub fn transform_for_distribution(distribution_name: &str) -> &'static str {
    match distribution_name {
        "Beta" => "logit",
        "Gamma" | "Exponential" | "ChiSquared" | "InverseGamma" => "log",
        _ => "identity", // Default to unconstrained (including discrete like Bernoulli)
    }
}

/// Composite transform for multiple parameters
pub struct CompositeTransform {
    transforms: Vec<Box<dyn ParameterTransform>>,
}

impl CompositeTransform {
    /// Create a new composite transform from a vector of transforms
    pub fn new(transforms: Vec<Box<dyn ParameterTransform>>) -> Self {
        Self { transforms }
    }

    /// Transform a vector of parameters
    pub fn transform_vector(&self, constrained: &[f64]) -> Vec<f64> {
        constrained
            .iter()
            .zip(&self.transforms)
            .map(|(value, transform)| transform.transform(*value))
            .collect()
    }

    /// Inverse transform a vector of parameters
    pub fn inverse_transform_vector(&self, unconstrained: &[f64]) -> Vec<f64> {
        unconstrained
            .iter()
            .zip(&self.transforms)
            .map(|(value, transform)| transform.inverse_transform(*value))
            .collect()
    }

    /// Total log Jacobian for all parameters
    pub fn log_abs_det_jacobian_vector(&self, unconstrained: &[f64]) -> f64 {
        unconstrained
            .iter()
            .zip(&self.transforms)
            .map(|(value, transform)| transform.log_abs_det_jacobian(*value))
            .sum()
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_transform_registry() {
        let registry = TransformRegistry::new();

        // Check default transforms are registered
        assert!(registry.get("identity").is_some());
        assert!(registry.get("logit").is_some());
        assert!(registry.get("log").is_some());
        assert!(registry.get("unknown").is_none());
    }

    #[test]
    fn test_distribution_mapping() {
        assert_eq!(transform_for_distribution("Beta"), "logit");
        assert_eq!(transform_for_distribution("Bernoulli"), "identity");
        assert_eq!(transform_for_distribution("Gamma"), "log");
        assert_eq!(transform_for_distribution("Exponential"), "log");
        assert_eq!(transform_for_distribution("Normal"), "identity");
        assert_eq!(transform_for_distribution("StudentT"), "identity");
        assert_eq!(transform_for_distribution("Unknown"), "identity");
    }

    #[test]
    fn test_composite_transform() {
        let transforms: Vec<Box<dyn ParameterTransform>> = vec![
            Box::new(LogitTransform),    // For Beta parameter
            Box::new(LogTransform),      // For Gamma parameter
            Box::new(IdentityTransform), // For Normal parameter
        ];

        let composite = CompositeTransform::new(transforms);

        // Test with constrained values
        let constrained = vec![
            0.7,  // Beta param
            2.0,  // Gamma param
            -1.5, // Normal param
        ];

        let unconstrained = composite.transform_vector(&constrained);
        let back = composite.inverse_transform_vector(&unconstrained);

        // Check roundtrip
        for (original, recovered) in constrained.iter().zip(back.iter()) {
            assert_relative_eq!(original, recovered, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_composite_jacobian() {
        let transforms: Vec<Box<dyn ParameterTransform>> = vec![Box::new(IdentityTransform), Box::new(LogTransform)];

        let composite = CompositeTransform::new(transforms);

        // Test unconstrained values
        let unconstrained = vec![
            0.5, // Identity: jacobian = 0
            2.0, // Log: jacobian = 2.0
        ];

        let total_log_jac = composite.log_abs_det_jacobian_vector(&unconstrained);

        // Total should be 0 + 2.0 = 2.0
        assert_relative_eq!(total_log_jac, 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_custom_transform_registration() {
        let mut registry = TransformRegistry::new();

        // Register a custom transform (using IdentityTransform as placeholder)
        registry.register("custom".to_string(), Box::new(IdentityTransform));

        assert!(registry.get("custom").is_some());
    }
}
