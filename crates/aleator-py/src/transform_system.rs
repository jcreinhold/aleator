//! Type-safe transform system for distribution constraints.
//!
//! This module provides a strongly-typed approach to distribution transforms,
//! replacing error-prone string-based tracking with compile-time guarantees.

use aleator::autodiff::api::values::TrackedValue;
use std::fmt;

/// Strongly-typed distribution constraint types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintType {
    /// No constraint (e.g., Normal, Cauchy)
    Unconstrained,
    /// Positive values (e.g., Gamma, Exponential, `HalfNormal`)
    Positive,
    /// Values in (0, 1) (e.g., Beta)
    UnitInterval,
    /// Values in a bounded interval (e.g., Uniform)
    Bounded { low: i32, high: i32 }, // Using i32 for simplicity in this example
}

/// Transform specification for a parameter.
#[derive(Debug, Clone, Copy)]
pub enum TransformSpec {
    /// Identity transform (no transformation needed)
    Identity,
    /// Exponential transform for positive constraints
    Exp,
    /// Logit transform for unit interval constraints
    Logit,
    /// Affine transform for bounded intervals
    #[allow(dead_code)] // Reserved for bounded distributions
    Affine { low: f64, high: f64 },
}

impl TransformSpec {
    /// Create transform spec from constraint type.
    pub fn from_constraint(constraint: ConstraintType) -> Self {
        match constraint {
            ConstraintType::Unconstrained => Self::Identity,
            ConstraintType::Positive => Self::Exp,
            ConstraintType::UnitInterval => Self::Logit,
            ConstraintType::Bounded { .. } => {
                // For now, we'll use identity. Real implementation would compute affine params
                Self::Identity
            }
        }
    }

    /// Apply forward transform (unconstrained -> constrained).
    pub fn forward(&self, value: TrackedValue, is_recording: bool) -> TrackedValue {
        match self {
            Self::Identity => value,
            Self::Exp => {
                if is_recording {
                    value.exp()
                } else {
                    TrackedValue::immediate(value.as_f64().exp())
                }
            }
            Self::Logit => {
                if is_recording {
                    // sigmoid(x) = 1 / (1 + exp(-x))
                    let one = TrackedValue::immediate(1.0);
                    #[allow(clippy::arithmetic_side_effects)] // Mathematical formula
                    {
                        let neg_value = TrackedValue::immediate(0.0) - value;
                        let exp_neg = neg_value.exp();
                        let denom = one + exp_neg;
                        one / denom
                    }
                } else {
                    let x = value.as_f64();
                    TrackedValue::immediate(1.0 / (1.0 + (-x).exp()))
                }
            }
            Self::Affine { low, high } => {
                if is_recording {
                    // Map from unconstrained to (low, high)
                    let sigmoid = self.forward(value, true); // Apply logit first
                    #[allow(clippy::arithmetic_side_effects)] // Mathematical formula
                    {
                        let range = TrackedValue::immediate(high - low);
                        let low_val = TrackedValue::immediate(*low);
                        low_val + sigmoid * range
                    }
                } else {
                    #[allow(clippy::arithmetic_side_effects)] // Mathematical formula
                    {
                        let sigmoid = 1.0 / (1.0 + (-value.as_f64()).exp());
                        TrackedValue::immediate(low + sigmoid * (high - low))
                    }
                }
            }
        }
    }

    /// Apply inverse transform (constrained -> unconstrained).
    #[allow(dead_code)] // Will be used in NUTS sampler
    pub fn inverse(&self, value: f64) -> f64 {
        match self {
            Self::Identity => value,
            Self::Exp => value.ln(),
            Self::Logit => {
                // logit(p) = log(p / (1 - p))
                let clamped = value.clamp(1e-7, 1.0 - 1e-7);
                (clamped / (1.0 - clamped)).ln()
            }
            Self::Affine { low, high } => {
                // Map from (low, high) to unconstrained
                let normalized = (value - low) / (high - low);
                let clamped = normalized.clamp(1e-7, 1.0 - 1e-7);
                (clamped / (1.0 - clamped)).ln()
            }
        }
    }
}

/// Distribution type enumeration for type-safe handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributionType {
    Normal,
    Gamma,
    Beta,
    Uniform,
    Bernoulli,
    Exponential,
    Cauchy,
    HalfCauchy,
    HalfNormal,
    StudentT,
    Categorical,
}

impl DistributionType {
    /// Get the constraint type for this distribution.
    pub fn constraint(self) -> ConstraintType {
        match self {
            Self::Normal | Self::Cauchy | Self::StudentT | Self::Categorical => ConstraintType::Unconstrained,
            Self::Gamma | Self::Exponential | Self::HalfNormal | Self::HalfCauchy => ConstraintType::Positive,
            Self::Beta | Self::Bernoulli => ConstraintType::UnitInterval,
            Self::Uniform => ConstraintType::Bounded { low: 0, high: 1 }, // Default bounds
        }
    }

    /// Get the transform specification for this distribution.
    pub fn transform_spec(self) -> TransformSpec {
        TransformSpec::from_constraint(self.constraint())
    }

    /// Parse from string (for backwards compatibility).
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "Normal" => Some(Self::Normal),
            "Gamma" => Some(Self::Gamma),
            "Beta" => Some(Self::Beta),
            "Uniform" => Some(Self::Uniform),
            "Bernoulli" => Some(Self::Bernoulli),
            "Exponential" => Some(Self::Exponential),
            "Cauchy" => Some(Self::Cauchy),
            "HalfCauchy" => Some(Self::HalfCauchy),
            "HalfNormal" => Some(Self::HalfNormal),
            "StudentT" => Some(Self::StudentT),
            "Categorical" => Some(Self::Categorical),
            _ => None,
        }
    }
}

impl fmt::Display for DistributionType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Normal => write!(f, "Normal"),
            Self::Gamma => write!(f, "Gamma"),
            Self::Beta => write!(f, "Beta"),
            Self::Uniform => write!(f, "Uniform"),
            Self::Bernoulli => write!(f, "Bernoulli"),
            Self::Exponential => write!(f, "Exponential"),
            Self::Cauchy => write!(f, "Cauchy"),
            Self::HalfCauchy => write!(f, "HalfCauchy"),
            Self::HalfNormal => write!(f, "HalfNormal"),
            Self::StudentT => write!(f, "StudentT"),
            Self::Categorical => write!(f, "Categorical"),
        }
    }
}

/// Transform manager for handling parameter transforms efficiently.
#[derive(Debug, Clone)]
pub struct TransformManager {
    /// Transform specifications for each parameter.
    transforms: Vec<Option<TransformSpec>>,
}

impl TransformManager {
    /// Create a new transform manager for the given number of parameters.
    pub fn new(num_params: usize) -> Self {
        Self {
            transforms: vec![None; num_params],
        }
    }

    /// Register a transform for a parameter.
    pub fn register(&mut self, param_idx: usize, dist_type: DistributionType) {
        if let Some(transform_slot) = self.transforms.get_mut(param_idx) {
            *transform_slot = Some(dist_type.transform_spec());
        }
    }

    /// Apply forward transform to a value.
    pub fn apply_forward(&self, value: TrackedValue, param_idx: usize, is_recording: bool) -> TrackedValue {
        self.transforms
            .get(param_idx)
            .and_then(|t| t.as_ref())
            .map_or(value, |spec| spec.forward(value, is_recording))
    }

    /// Apply inverse transform to a value.
    #[allow(dead_code)] // Will be used in NUTS sampler
    pub fn apply_inverse(&self, value: f64, param_idx: usize) -> f64 {
        self.transforms
            .get(param_idx)
            .and_then(|t| t.as_ref())
            .map_or(value, |spec| spec.inverse(value))
    }

    /// Get transform spec for a parameter.
    pub fn get_transform(&self, param_idx: usize) -> Option<TransformSpec> {
        self.transforms.get(param_idx).and_then(|t| *t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transform_specs() {
        // Test exp transform
        let exp_transform = TransformSpec::Exp;
        let value = TrackedValue::immediate(-1.0);
        let transformed = exp_transform.forward(value, false);
        assert!((transformed.as_f64() - 0.367_879_4).abs() < 1e-6);

        // Test logit transform
        let logit_transform = TransformSpec::Logit;
        let value = TrackedValue::immediate(0.0);
        let transformed = logit_transform.forward(value, false);
        assert!((transformed.as_f64() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_distribution_constraints() {
        assert_eq!(DistributionType::Normal.constraint(), ConstraintType::Unconstrained);
        assert_eq!(DistributionType::Gamma.constraint(), ConstraintType::Positive);
        assert_eq!(DistributionType::Beta.constraint(), ConstraintType::UnitInterval);
    }
}
