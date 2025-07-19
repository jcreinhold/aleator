//! Parameter transformations for constrained spaces.
//!
//! HMC samples in unconstrained space, but many distributions have constrained
//! parameters. This module provides transformations between constrained and
//! unconstrained spaces with proper Jacobian corrections.

mod identity;
mod log;
mod logit;

pub use identity::IdentityTransform;
pub use log::LogTransform;
pub use logit::LogitTransform;

use aleator_core::backend::ComputationBackend;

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
