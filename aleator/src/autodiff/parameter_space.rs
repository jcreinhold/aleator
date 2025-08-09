//! Type-safe parameter space management for autodiff.
//!
//! # Design Rationale
//!
//! This module implements compile-time safety for parameter spaces in probabilistic
//! programming. We distinguish two mathematically distinct spaces:
//!
//! - **Unconstrained Space (ℝⁿ)**: Where NUTS/HMC samplers operate
//! - **Constrained Space**: Where distributions compute (positive reals, unit intervals, etc.)
//!
//! ## Why Type Safety?
//!
//! Previous gradient flow bugs arose from mixing these spaces at runtime.
//! This system makes such bugs impossible at compile time while maintaining
//! zero runtime overhead through phantom types.
//!
//! ## Mathematical Correctness
//!
//! The type system enforces the correct gradient flow chain:
//! 1. Distribution gradients computed w.r.t. constrained parameters
//! 2. Chain rule applied through transforms (Exp, Sigmoid, etc.)
//! 3. Final gradients accumulated to unconstrained parameter memory

#![allow(clippy::arithmetic_side_effects)]

use crate::transforms::{Constrained, Transform, Unconstrained};
use fxhash::FxHashMap;
use std::marker::PhantomData;

// ============================================================================
// Parameter Space Type System
// ============================================================================

/// Marker type for parameters in unconstrained space (ℝ).
///
/// This is where NUTS/HMC samplers operate - unrestricted real numbers
/// that can be sampled without constraint handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnconstrainedSpace {}

/// Marker type for parameters in constrained space.
///
/// This is where distributions operate - domain-specific constraints
/// like positive reals for Gamma, unit intervals for Beta, etc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstrainedSpace {}

/// A type-safe parameter identifier that tracks its mathematical space.
///
/// Uses phantom types to distinguish parameter spaces at compile time
/// while compiling to a simple index at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Parameter<Space> {
    /// The parameter index in memory/registers.
    index: usize,
    /// Phantom type marker for parameter space.
    _phantom: PhantomData<Space>,
}

impl<Space> Parameter<Space> {
    /// Create a new typed parameter.
    pub const fn new(index: usize) -> Self {
        Self {
            index,
            _phantom: PhantomData,
        }
    }

    /// Get the parameter index for runtime operations.
    pub const fn index(self) -> usize {
        self.index
    }

    /// Convert to raw index (unsafe - loses type information).
    ///
    /// Only use when interfacing with untyped systems.
    pub const fn into_raw_index(self) -> usize {
        self.index
    }
}

/// Type alias for unconstrained parameters (NUTS/HMC storage).
pub type UnconstrainedParam = Parameter<UnconstrainedSpace>;

/// Type alias for constrained parameters (distribution computation).
pub type ConstrainedParam = Parameter<ConstrainedSpace>;

// ============================================================================
// Transform Chain Management
// ============================================================================

/// Information about a parameter transform.
#[derive(Debug)]
pub struct ParameterTransform {
    /// The unconstrained source parameter.
    pub unconstrained: UnconstrainedParam,
    /// The constrained target parameter.
    pub constrained: ConstrainedParam,
    /// The transform that maps between spaces.
    pub transform: Box<dyn Transform>,
}

impl ParameterTransform {
    /// Create a new parameter transform.
    pub fn new(
        unconstrained: UnconstrainedParam,
        constrained: ConstrainedParam,
        transform: Box<dyn Transform>,
    ) -> Self {
        Self {
            unconstrained,
            constrained,
            transform,
        }
    }

    /// Apply the forward transform (unconstrained → constrained).
    pub fn forward(&self, unconstrained_value: Unconstrained) -> Constrained {
        self.transform.forward(unconstrained_value)
    }

    /// Apply the inverse transform (constrained → unconstrained).
    pub fn inverse(&self, constrained_value: Constrained) -> Unconstrained {
        self.transform.inverse(constrained_value)
    }

    /// Compute log Jacobian determinant for this transform.
    pub fn log_abs_det_jacobian(&self, unconstrained_value: Unconstrained) -> f64 {
        self.transform.log_abs_det_jacobian(unconstrained_value)
    }

    /// Apply chain rule for gradient flow.
    ///
    /// Given gradient w.r.t. constrained parameter and unconstrained value,
    /// returns gradient w.r.t. unconstrained parameter.
    pub fn gradient_chain_rule(&self, constrained_grad: f64, unconstrained_value: Unconstrained) -> f64 {
        // Chain rule: ∂f/∂x_unconstrained = ∂f/∂x_constrained * ∂x_constrained/∂x_unconstrained
        let jacobian = self.jacobian_gradient(unconstrained_value);
        constrained_grad * jacobian
    }

    /// Get the derivative of the transform for chain rule application.
    fn jacobian_gradient(&self, unconstrained_value: Unconstrained) -> f64 {
        // Use numerical differentiation to compute transform derivative
        // For standard transforms like Exp, Sigmoid, this matches analytical derivatives
        const EPS: f64 = 1e-8;
        let x = unconstrained_value.value();

        let forward_plus = self.transform.forward(Unconstrained::new(x + EPS));
        let forward_minus = self.transform.forward(Unconstrained::new(x - EPS));

        (forward_plus.value() - forward_minus.value()) / (2.0 * EPS)
    }
}

/// Registry for managing parameter space relationships.
///
/// This is the "single source of truth" for parameter transforms,
/// enabling compile-time safe gradient flow.
pub struct ParameterSpaceRegistry {
    /// Maps constrained parameters to their transform information.
    constrained_to_transform: FxHashMap<ConstrainedParam, ParameterTransform>,
    /// Maps unconstrained parameters to their constrained derivatives.
    unconstrained_to_constrained: FxHashMap<UnconstrainedParam, Vec<ConstrainedParam>>,
    /// Next parameter index to allocate.
    next_index: usize,
}

impl ParameterSpaceRegistry {
    /// Create a new parameter space registry.
    pub fn new() -> Self {
        Self {
            constrained_to_transform: FxHashMap::default(),
            unconstrained_to_constrained: FxHashMap::default(),
            next_index: 0,
        }
    }

    /// Allocate a new unconstrained parameter.
    ///
    /// This represents storage in NUTS/HMC parameter memory.
    pub fn allocate_unconstrained(&mut self) -> UnconstrainedParam {
        let param = UnconstrainedParam::new(self.next_index);
        self.next_index += 1;
        param
    }

    /// Allocate a new constrained parameter.
    ///
    /// This represents a parameter in distribution-specific space.
    /// Note: This allocates without transform information - mainly for IR construction.
    pub fn allocate_constrained(&mut self) -> ConstrainedParam {
        let param = ConstrainedParam::new(self.next_index);
        self.next_index += 1;
        param
    }

    /// Create a constrained parameter via transform.
    ///
    /// This establishes the mathematical relationship for gradient flow:
    /// constrained = transform(unconstrained)
    pub fn create_constrained(
        &mut self,
        unconstrained: UnconstrainedParam,
        transform: Box<dyn Transform>,
    ) -> ConstrainedParam {
        let constrained = ConstrainedParam::new(self.next_index);
        self.next_index += 1;

        // Create transform relationship
        let param_transform = ParameterTransform::new(unconstrained, constrained, transform);

        // Register bidirectional mapping
        self.constrained_to_transform.insert(constrained, param_transform);
        self.unconstrained_to_constrained
            .entry(unconstrained)
            .or_default()
            .push(constrained);

        constrained
    }

    /// Get the transform information for a constrained parameter.
    pub fn get_transform(&self, constrained: ConstrainedParam) -> Option<&ParameterTransform> {
        self.constrained_to_transform.get(&constrained)
    }

    /// Get the unconstrained source of a constrained parameter.
    pub fn get_unconstrained_source(&self, constrained: ConstrainedParam) -> Option<UnconstrainedParam> {
        self.constrained_to_transform
            .get(&constrained)
            .map(|transform| transform.unconstrained)
    }

    /// Apply gradient chain rule for a constrained parameter.
    ///
    /// This is the core of type-safe gradient flow - ensures gradients
    /// flow from constrained space back to unconstrained parameter memory.
    pub fn apply_gradient_chain_rule(
        &self,
        constrained: ConstrainedParam,
        constrained_grad: f64,
        unconstrained_value: Unconstrained,
    ) -> Option<(UnconstrainedParam, f64)> {
        let transform = self.constrained_to_transform.get(&constrained)?;
        let unconstrained_grad = transform.gradient_chain_rule(constrained_grad, unconstrained_value);
        Some((transform.unconstrained, unconstrained_grad))
    }

    /// Get all constrained parameters derived from an unconstrained parameter.
    pub fn get_constrained_derivatives(&self, unconstrained: UnconstrainedParam) -> &[ConstrainedParam] {
        self.unconstrained_to_constrained
            .get(&unconstrained)
            .map_or(&[], std::vec::Vec::as_slice)
    }

    /// Get the total number of parameters allocated.
    pub fn total_params(&self) -> usize {
        self.next_index
    }

    /// Check if a constrained parameter exists.
    pub fn contains_constrained(&self, constrained: ConstrainedParam) -> bool {
        self.constrained_to_transform.contains_key(&constrained)
    }

    /// Check if an unconstrained parameter exists.
    pub fn contains_unconstrained(&self, unconstrained: UnconstrainedParam) -> bool {
        self.unconstrained_to_constrained.contains_key(&unconstrained)
    }
}

impl Default for ParameterSpaceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Conversion Utilities
// ============================================================================

/// Convert raw parameter index to typed parameter (unsafe).
///
/// This should only be used when interfacing with legacy untyped systems.
/// The caller must ensure the parameter space is correct.
impl UnconstrainedParam {
    /// Create from raw index (unsafe - no space verification).
    ///
    /// # Safety
    ///
    /// The caller must ensure the index refers to a valid unconstrained parameter
    /// that has been properly allocated in the parameter space registry.
    pub const unsafe fn from_raw_index(index: usize) -> Self {
        Self::new(index)
    }
}

impl ConstrainedParam {
    /// Create from raw index (unsafe - no space verification).
    ///
    /// # Safety
    ///
    /// The caller must ensure the index refers to a valid constrained parameter
    /// that has been properly allocated in the parameter space registry.
    pub const unsafe fn from_raw_index(index: usize) -> Self {
        Self::new(index)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::transforms::{ExpTransform, SigmoidTransform};

    #[test]
    fn test_parameter_creation() {
        let mut registry = ParameterSpaceRegistry::new();

        // Create unconstrained parameter
        let unconstrained = registry.allocate_unconstrained();
        assert_eq!(unconstrained.index(), 0);

        // Transform to constrained space
        let constrained = registry.create_constrained(unconstrained, Box::new(ExpTransform));
        assert_eq!(constrained.index(), 1);

        // Verify relationships
        assert_eq!(registry.get_unconstrained_source(constrained), Some(unconstrained));
        assert!(registry.contains_constrained(constrained));
        assert!(registry.contains_unconstrained(unconstrained));
    }

    #[test]
    fn test_gradient_chain_rule() {
        let mut registry = ParameterSpaceRegistry::new();

        // Create Gamma parameter: unconstrained → Exp → positive
        let unconstrained = registry.allocate_unconstrained();
        let constrained = registry.create_constrained(unconstrained, Box::new(ExpTransform));

        // Test gradient flow
        let unconstrained_value = Unconstrained::new(1.0); // exp(1.0) ≈ 2.718
        let constrained_grad = 0.5; // Some gradient w.r.t. positive value

        let result = registry.apply_gradient_chain_rule(constrained, constrained_grad, unconstrained_value);

        assert!(result.is_some());
        let (target_param, unconstrained_grad) = result.unwrap();
        assert_eq!(target_param, unconstrained);

        // For exp transform: d/dx[exp(x)] = exp(x)
        // So gradient should be: constrained_grad * exp(1.0) ≈ 0.5 * 2.718
        assert!(0.5f64.mul_add(-1.0_f64.exp(), unconstrained_grad).abs() < 1e-6);
    }

    #[test]
    fn test_multiple_transforms() {
        let mut registry = ParameterSpaceRegistry::new();

        // Create two different transform chains
        let gamma_unconstrained = registry.allocate_unconstrained();
        let beta_unconstrained = registry.allocate_unconstrained();

        let gamma_positive = registry.create_constrained(gamma_unconstrained, Box::new(ExpTransform));

        let beta_unit = registry.create_constrained(beta_unconstrained, Box::new(SigmoidTransform));

        // Verify separate mappings
        assert_eq!(
            registry.get_unconstrained_source(gamma_positive),
            Some(gamma_unconstrained)
        );
        assert_eq!(registry.get_unconstrained_source(beta_unit), Some(beta_unconstrained));

        // Verify total parameters
        assert_eq!(registry.total_params(), 4); // 2 unconstrained + 2 constrained
    }

    #[test]
    fn test_compile_time_safety() {
        let mut registry = ParameterSpaceRegistry::new();

        let unconstrained = registry.allocate_unconstrained();
        let constrained = registry.create_constrained(unconstrained, Box::new(ExpTransform));

        // These should be different types at compile time
        fn takes_unconstrained(_param: UnconstrainedParam) {}
        fn takes_constrained(_param: ConstrainedParam) {}

        takes_unconstrained(unconstrained); // ✓ Compiles
        takes_constrained(constrained); // ✓ Compiles

        // takes_unconstrained(constrained);  // ✗ Would not compile
        // takes_constrained(unconstrained);  // ✗ Would not compile
    }
}
