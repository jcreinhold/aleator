//! Type-safe transform system for constrained parameters.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles, this module provides a single,
//! unified transform system that makes parameter spaces **screamingly obvious**
//! through types. Inspired by Stan and `NumPyro` but with Rust's type safety.
//!
//! ## Core Principles
//!
//! 1. **Type Safety**: `Unconstrained` and `Constrained` types prevent confusion
//! 2. **Single Source of Truth**: All transforms live here, nowhere else
//! 3. **Zero-Cost Abstractions**: Types compile away, transforms inline
//! 4. **Deep Module**: Simple interface, powerful implementation
//!
//! ## Why These Types?
//!
//! The fundamental bug in our system was passing unconstrained values where
//! constrained were needed (e.g., using logit-space value as Bernoulli's p).
//! These types make such errors impossible at compile time.

use std::fmt;
use std::ops::{Deref, DerefMut};

// ============================================================================
// Type-Safe Parameter Spaces
// ============================================================================

/// A parameter value in unconstrained space (ℝ).
///
/// NUTS and other MCMC samplers work in this space because it allows
/// unrestricted movement and simplifies proposal distributions.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(transparent)]
pub struct Unconstrained(pub f64);

impl Unconstrained {
    /// Create a new unconstrained value.
    #[inline]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Get the raw f64 value.
    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// Check if the value is finite.
    #[inline]
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

impl Deref for Unconstrained {
    type Target = f64;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Unconstrained {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<f64> for Unconstrained {
    #[inline]
    fn from(value: f64) -> Self {
        Self(value)
    }
}

impl fmt::Display for Unconstrained {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U({})", self.0)
    }
}

/// A parameter value in constrained space.
///
/// Models work in this space because distributions have natural constraints
/// (e.g., Beta requires \[0,1\], Gamma requires positive values).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(transparent)]
pub struct Constrained(pub f64);

impl Constrained {
    /// Create a new constrained value.
    ///
    /// Note: This doesn't validate constraints - that's the transform's job.
    #[inline]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Get the raw f64 value.
    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// Check if the value is finite.
    #[inline]
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

impl Deref for Constrained {
    type Target = f64;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Constrained {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<f64> for Constrained {
    #[inline]
    fn from(value: f64) -> Self {
        Self(value)
    }
}

impl fmt::Display for Constrained {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "C({})", self.0)
    }
}

// ============================================================================
// Constraints
// ============================================================================

/// A constraint on parameter values.
///
/// Constraints define the valid domain for parameters. Following `NumPyro`,
/// constraints are first-class objects that can be composed and transformed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Constraint {
    /// No constraint - all real numbers valid
    Real,
    /// Positive constraint: (0, ∞)
    Positive,
    /// Non-negative constraint: [0, ∞)
    NonNegative,
    /// Unit interval: [0, 1]
    UnitInterval,
    /// Open unit interval: (0, 1)
    OpenUnitInterval,
    /// Greater than lower bound: (lower, ∞)
    GreaterThan(f64),
    /// Less than upper bound: (-∞, upper)
    LessThan(f64),
    /// Interval: [lower, upper]
    Interval(f64, f64),
    /// Simplex: non-negative values that sum to 1
    Simplex(usize),
}

impl Constraint {
    /// Check if a constrained value satisfies this constraint.
    pub fn check(&self, value: Constrained) -> bool {
        let v = value.0;
        match self {
            Self::Real => v.is_finite(),
            Self::Positive => v > 0.0 && v.is_finite(),
            Self::NonNegative => v >= 0.0 && v.is_finite(),
            Self::UnitInterval => (0.0..=1.0).contains(&v),
            Self::OpenUnitInterval => v > 0.0 && v < 1.0,
            Self::GreaterThan(lower) => v > *lower && v.is_finite(),
            Self::LessThan(upper) => v < *upper && v.is_finite(),
            Self::Interval(lower, upper) => v >= *lower && v <= *upper,
            Self::Simplex(_) => false, // Need vector for simplex
        }
    }

    /// Get a feasible initial value for this constraint.
    pub fn feasible_value(&self) -> Constrained {
        Constrained(match self {
            Self::Real => 0.0,
            Self::Positive | Self::NonNegative => 1.0,
            Self::UnitInterval | Self::OpenUnitInterval => 0.5,
            Self::GreaterThan(lower) => lower + 1.0,
            Self::LessThan(upper) => upper - 1.0,
            Self::Interval(lower, upper) => (lower + upper) / 2.0,
            Self::Simplex(n) => 1.0 / (*n as f64),
        })
    }
}

// ============================================================================
// Transform Trait
// ============================================================================

/// A bijective transform between constrained and unconstrained spaces.
///
/// This trait provides type-safe transformations that make it impossible
/// to accidentally use the wrong space.
pub trait Transform: fmt::Debug + Send + Sync {
    /// Transform from unconstrained to constrained space.
    ///
    /// This is the forward transform used when NUTS provides unconstrained
    /// parameters and the model needs constrained values.
    fn forward(&self, unconstrained: Unconstrained) -> Constrained;

    /// Transform from constrained to unconstrained space.
    ///
    /// This is the inverse transform used when initializing NUTS from
    /// constrained values.
    fn inverse(&self, constrained: Constrained) -> Unconstrained;

    /// Log absolute determinant of the Jacobian.
    ///
    /// This is ∂constrained/∂unconstrained evaluated at the unconstrained value.
    /// Needed for probability density corrections.
    fn log_abs_det_jacobian(&self, unconstrained: Unconstrained) -> f64;

    /// The constraint this transform satisfies.
    fn constraint(&self) -> Constraint;

    /// Name of this transform for debugging.
    fn name(&self) -> &str;
}

// ============================================================================
// Concrete Transforms
// ============================================================================

/// Identity transform (no transformation).
#[derive(Debug, Clone, Copy)]
pub struct IdentityTransform;

impl Transform for IdentityTransform {
    #[inline]
    fn forward(&self, u: Unconstrained) -> Constrained {
        Constrained(u.0)
    }

    #[inline]
    fn inverse(&self, c: Constrained) -> Unconstrained {
        Unconstrained(c.0)
    }

    #[inline]
    fn log_abs_det_jacobian(&self, _u: Unconstrained) -> f64 {
        0.0 // Jacobian is 1, log(1) = 0
    }

    fn constraint(&self) -> Constraint {
        Constraint::Real
    }

    fn name(&self) -> &'static str {
        "identity"
    }
}

/// Exponential transform for positive constraint.
///
/// Forward: y = exp(x)
/// Inverse: x = log(y)
/// Jacobian: |dy/dx| = exp(x) = y, so log|J| = x
#[derive(Debug, Clone, Copy)]
pub struct ExpTransform;

impl Transform for ExpTransform {
    #[inline]
    fn forward(&self, u: Unconstrained) -> Constrained {
        // Clamp to prevent overflow
        let x = u.0.min(700.0);
        Constrained(x.exp())
    }

    #[inline]
    fn inverse(&self, c: Constrained) -> Unconstrained {
        // Clamp to prevent log(0)
        let y = c.0.max(1e-300);
        Unconstrained(y.ln())
    }

    #[inline]
    fn log_abs_det_jacobian(&self, u: Unconstrained) -> f64 {
        u.0 // log(exp(x)) = x
    }

    fn constraint(&self) -> Constraint {
        Constraint::Positive
    }

    fn name(&self) -> &'static str {
        "exp"
    }
}

/// Sigmoid transform for unit interval constraint.
///
/// Forward: y = 1 / (1 + exp(-x))
/// Inverse: x = log(y / (1 - y))
/// Jacobian: |dy/dx| = y * (1 - y), so log|J| = log(y) + log(1 - y)
#[derive(Debug, Clone, Copy)]
pub struct SigmoidTransform;

impl Transform for SigmoidTransform {
    #[inline]
    fn forward(&self, u: Unconstrained) -> Constrained {
        // Numerically stable sigmoid
        let x = u.0;
        let sigmoid = if x >= 0.0 {
            let exp_neg_x = (-x).exp();
            1.0 / (1.0 + exp_neg_x)
        } else {
            let exp_x = x.exp();
            exp_x / (1.0 + exp_x)
        };

        // Clamp to avoid exact 0 or 1 which cause issues in likelihood computations
        Constrained(sigmoid.clamp(1e-7, 1.0 - 1e-7))
    }

    #[inline]
    fn inverse(&self, c: Constrained) -> Unconstrained {
        // Clamp to avoid numerical issues at boundaries
        let y = c.0.clamp(1e-7, 1.0 - 1e-7);
        Unconstrained((y / (1.0 - y)).ln())
    }

    #[inline]
    fn log_abs_det_jacobian(&self, u: Unconstrained) -> f64 {
        // For numerical stability, compute directly from x
        // log|J| = log(sigmoid(x)) + log(1 - sigmoid(x))
        //       = -log(1 + exp(x)) - log(1 + exp(-x))
        let x = u.0;
        let neg_x = -x;
        let softplus_x = if x > 0.0 {
            x + (-x).exp().ln_1p()
        } else {
            x.exp().ln_1p()
        };
        let softplus_neg_x = if neg_x > 0.0 {
            neg_x + (-neg_x).exp().ln_1p()
        } else {
            neg_x.exp().ln_1p()
        };
        -(softplus_x + softplus_neg_x)
    }

    fn constraint(&self) -> Constraint {
        Constraint::OpenUnitInterval
    }

    fn name(&self) -> &'static str {
        "sigmoid"
    }
}

/// Lower bound transform.
///
/// Forward: y = exp(x) + lower
/// Inverse: x = log(y - lower)
/// Jacobian: |dy/dx| = exp(x), so log|J| = x
#[derive(Debug, Clone, Copy)]
pub struct LowerBoundTransform {
    /// The lower bound value.
    pub lower: f64,
}

impl Transform for LowerBoundTransform {
    #[inline]
    fn forward(&self, u: Unconstrained) -> Constrained {
        let x = u.0.min(700.0); // Prevent overflow
        Constrained(x.exp() + self.lower)
    }

    #[inline]
    fn inverse(&self, c: Constrained) -> Unconstrained {
        let y = (c.0 - self.lower).max(1e-300); // Prevent log(0)
        Unconstrained(y.ln())
    }

    #[inline]
    fn log_abs_det_jacobian(&self, u: Unconstrained) -> f64 {
        u.0
    }

    fn constraint(&self) -> Constraint {
        Constraint::GreaterThan(self.lower)
    }

    fn name(&self) -> &'static str {
        "lower_bound"
    }
}

// ============================================================================
// Transform Registry
// ============================================================================

/// Registry for automatic transform selection.
///
/// This is the SINGLE SOURCE OF TRUTH for mapping distributions to transforms.
/// Following `NumPyro`'s `biject_to` pattern, this provides automatic
/// mapping from constraints to appropriate transforms.
pub struct TransformRegistry;

impl TransformRegistry {
    /// Get the appropriate transform for a constraint.
    ///
    /// This is the main entry point for transform selection.
    #[allow(clippy::match_same_arms)]
    pub fn biject_to(constraint: Constraint) -> Box<dyn Transform> {
        match constraint {
            Constraint::Real => Box::new(IdentityTransform),
            Constraint::Positive => Box::new(ExpTransform),
            Constraint::NonNegative => Box::new(ExpTransform), // Could use SoftplusTransform
            Constraint::UnitInterval | Constraint::OpenUnitInterval => Box::new(SigmoidTransform),
            Constraint::GreaterThan(lower) => Box::new(LowerBoundTransform { lower }),
            Constraint::LessThan(_upper) => {
                // TODO: Implement UpperBoundTransform
                Box::new(IdentityTransform)
            }
            Constraint::Interval(_lower, _upper) => {
                // TODO: Implement IntervalTransform
                Box::new(SigmoidTransform)
            }
            Constraint::Simplex(_) => {
                // TODO: Would need StickBreakingTransform for vector
                Box::new(IdentityTransform)
            }
        }
    }

    /// Get constraint for a distribution type.
    ///
    /// This provides a SINGLE SOURCE OF TRUTH for distribution constraints.
    /// Every distribution has exactly one constraint defined here.
    #[allow(clippy::match_same_arms)]
    pub fn constraint_for_distribution(dist_type: &str) -> Constraint {
        match dist_type {
            "Normal" => Constraint::Real,
            "Beta" => Constraint::OpenUnitInterval,
            "Gamma" | "Exponential" => Constraint::Positive,
            "Uniform" => Constraint::Real, // TODO: Should use Interval with bounds
            "Bernoulli" | "Categorical" => Constraint::Real, // Discrete, no transform
            _ => Constraint::Real,         // Default to unconstrained
        }
    }

    /// Check if a distribution needs a transform.
    ///
    /// Returns true if the distribution has a non-identity transform.
    pub fn needs_transform(dist_type: &str) -> bool {
        !matches!(dist_type, "Normal" | "Bernoulli" | "Categorical")
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Transform a vector from unconstrained to constrained space.
#[inline]
pub fn transform_vector_forward(
    unconstrained: &[Unconstrained],
    transforms: &[Box<dyn Transform>],
) -> Vec<Constrained> {
    debug_assert_eq!(unconstrained.len(), transforms.len());
    unconstrained
        .iter()
        .zip(transforms.iter())
        .map(|(u, t)| t.forward(*u))
        .collect()
}

/// Transform a vector from constrained to unconstrained space.
#[inline]
pub fn transform_vector_inverse(constrained: &[Constrained], transforms: &[Box<dyn Transform>]) -> Vec<Unconstrained> {
    debug_assert_eq!(constrained.len(), transforms.len());
    constrained
        .iter()
        .zip(transforms.iter())
        .map(|(c, t)| t.inverse(*c))
        .collect()
}

/// Compute total log Jacobian adjustment for a vector of transforms.
#[inline]
pub fn total_log_jacobian(unconstrained: &[Unconstrained], transforms: &[Box<dyn Transform>]) -> f64 {
    debug_assert_eq!(unconstrained.len(), transforms.len());
    unconstrained
        .iter()
        .zip(transforms.iter())
        .map(|(u, t)| t.log_abs_det_jacobian(*u))
        .sum()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_type_safety() {
        // This test demonstrates that you can't accidentally mix spaces
        let _unconstrained = Unconstrained::new(0.0);
        let _constrained = Constrained::new(0.5);

        // These would be compile errors if uncommented:
        // let bad = unconstrained + constrained; // Error: can't mix types
        // let bad: Constrained = unconstrained; // Error: wrong type
    }

    #[test]
    fn test_exp_transform() {
        let transform = ExpTransform;

        // Forward and inverse
        let u = Unconstrained::new(2.0);
        let c = transform.forward(u);
        assert_relative_eq!(c.value(), 2.0_f64.exp());

        let u_recovered = transform.inverse(c);
        assert_relative_eq!(u_recovered.value(), u.value());

        // Jacobian
        assert_relative_eq!(transform.log_abs_det_jacobian(u), 2.0);
    }

    #[test]
    fn test_sigmoid_transform() {
        let transform = SigmoidTransform;

        // Forward and inverse
        let u = Unconstrained::new(0.5);
        let c = transform.forward(u);
        assert!(0.0 < c.value() && c.value() < 1.0);

        let u_recovered = transform.inverse(c);
        assert_relative_eq!(u_recovered.value(), u.value(), epsilon = 1e-10);

        // Check boundaries
        let u_neg = Unconstrained::new(-10.0);
        let c_neg = transform.forward(u_neg);
        assert_relative_eq!(c_neg.value(), 0.0, epsilon = 1e-4);

        let u_pos = Unconstrained::new(10.0);
        let c_pos = transform.forward(u_pos);
        assert_relative_eq!(c_pos.value(), 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_transform_registry() {
        // Test automatic selection
        let beta_constraint = TransformRegistry::constraint_for_distribution("Beta");
        assert_eq!(beta_constraint, Constraint::OpenUnitInterval);

        let transform = TransformRegistry::biject_to(beta_constraint);
        let u = Unconstrained::new(0.0);
        let c = transform.forward(u);
        assert_relative_eq!(c.value(), 0.5, epsilon = 1e-4); // Sigmoid(0) = 0.5

        // Test that Normal doesn't need transform
        assert!(!TransformRegistry::needs_transform("Normal"));
        assert!(TransformRegistry::needs_transform("Beta"));
    }

    #[test]
    fn test_constraint_checking() {
        let unit_interval = Constraint::UnitInterval;

        assert!(unit_interval.check(Constrained::new(0.5)));
        assert!(unit_interval.check(Constrained::new(0.0)));
        assert!(unit_interval.check(Constrained::new(1.0)));
        assert!(!unit_interval.check(Constrained::new(-0.1)));
        assert!(!unit_interval.check(Constrained::new(1.1)));

        let positive = Constraint::Positive;
        assert!(positive.check(Constrained::new(1.0)));
        assert!(!positive.check(Constrained::new(0.0)));
        assert!(!positive.check(Constrained::new(-1.0)));
    }
}
