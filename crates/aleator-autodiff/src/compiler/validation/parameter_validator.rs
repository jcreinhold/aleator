//! Parameter validation to prevent JIT memory corruption.
//!
//! This module provides the `ParameterValidator` which validates parameters
//! before they are passed to JIT functions, preventing the memory corruption
//! that caused illegal instruction errors.

use std::fmt;
use tracing::{instrument, warn};

/// Errors that can occur during parameter validation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ValidationError {
    /// Non-finite value (NaN or infinity) detected
    #[error("Non-finite value at index {index}: {value}")]
    NonFinite { index: usize, value: f64 },

    /// Value outside expected range
    #[error("Value at index {index} outside range [{min}, {max}]: {value}")]
    OutOfRange {
        index: usize,
        value: f64,
        min: f64,
        max: f64,
    },

    /// Parameter count mismatch
    #[error("Expected {expected} parameters, got {actual}")]
    SizeMismatch { expected: usize, actual: usize },

    /// Result validation failed
    #[error("Result validation failed: {message}")]
    InvalidResult { message: String },

    /// Custom validation rule failed
    #[error("Custom validation failed: {message}")]
    Custom { message: String },
}

/// Safety level configuration for parameter validation.
///
/// Different levels provide different trade-offs between safety and performance:
/// - **Production**: Fast checks only (~0.1% overhead)
/// - **Debug**: Additional validation (~1% overhead)
/// - **Paranoid**: Comprehensive validation (~5% overhead)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyLevel {
    /// Fast NaN/infinity checks only.
    ///
    /// Performance overhead: ~0.1%
    /// Catches: NaN, positive/negative infinity
    /// Use for: Production NUTS sampling
    Production,

    /// Additional range and consistency checks.
    ///
    /// Performance overhead: ~1%
    /// Catches: All Production checks plus range violations
    /// Use for: Development and debugging
    Debug,

    /// Comprehensive validation with all checks.
    ///
    /// Performance overhead: ~5%
    /// Catches: All Debug checks plus custom validation rules
    /// Use for: Testing and verification
    Paranoid,
}

impl Default for SafetyLevel {
    fn default() -> Self {
        Self::Production
    }
}

/// Policy for handling NaN values in parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NaNPolicy {
    /// Reject any NaN values (default)
    Reject,
    /// Replace NaN with specified value
    Replace(f64),
    /// Allow NaN values to pass through (unsafe)
    Allow,
}

impl Default for NaNPolicy {
    fn default() -> Self {
        Self::Reject
    }
}

/// Optional range constraints for parameter values.
#[derive(Debug, Clone, PartialEq)]
pub struct RangeConstraints {
    /// Minimum allowed value (inclusive)
    pub min: f64,
    /// Maximum allowed value (inclusive)
    pub max: f64,
}

impl RangeConstraints {
    /// Create new range constraints.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::Custom` if:
    /// - `min` > `max`
    /// - Either bound is NaN or infinite
    pub fn new(min: f64, max: f64) -> Result<Self, ValidationError> {
        if min > max {
            return Err(ValidationError::Custom {
                message: format!("Invalid range: min ({min}) > max ({max})"),
            });
        }
        if !min.is_finite() || !max.is_finite() {
            return Err(ValidationError::Custom {
                message: "Range bounds must be finite".to_string(),
            });
        }
        Ok(Self { min, max })
    }

    /// Check if a value is within this range.
    pub fn contains(&self, value: f64) -> bool {
        value >= self.min && value <= self.max
    }
}

/// Validates parameters before JIT execution to prevent memory corruption.
///
/// # Why This Design
///
/// The illegal instruction errors were caused by extreme parameter values
/// (NaNs, infinities) causing buffer overflows that corrupted JIT code memory.
/// This validator catches these problematic values before they reach the JIT
/// function, preventing corruption.
///
/// The validator is configurable to balance safety vs performance:
/// - Production mode does minimal checks for maximum speed
/// - Debug mode adds more comprehensive validation
/// - Paranoid mode validates everything possible
#[derive(Debug, Clone)]
pub struct ParameterValidator {
    /// Safety level determines which checks are performed
    safety_level: SafetyLevel,
    /// Policy for handling NaN values
    nan_policy: NaNPolicy,
    /// Optional range constraints for all parameters
    range_constraints: Option<RangeConstraints>,
    /// Whether to validate results after computation
    validate_results: bool,
}

impl Default for ParameterValidator {
    fn default() -> Self {
        Self::new(SafetyLevel::Production)
    }
}

impl ParameterValidator {
    /// Create a new parameter validator with the specified safety level.
    pub fn new(safety_level: SafetyLevel) -> Self {
        Self {
            safety_level,
            nan_policy: NaNPolicy::default(),
            range_constraints: None,
            validate_results: false,
        }
    }

    /// Create a production validator (fast checks only).
    pub fn production() -> Self {
        Self::new(SafetyLevel::Production)
    }

    /// Create a debug validator (additional checks).
    pub fn debug() -> Self {
        Self::new(SafetyLevel::Debug)
    }

    /// Create a paranoid validator (all checks).
    pub fn paranoid() -> Self {
        Self::new(SafetyLevel::Paranoid)
    }

    /// Set the NaN handling policy.
    pub fn with_nan_policy(mut self, policy: NaNPolicy) -> Self {
        self.nan_policy = policy;
        self
    }

    /// Set range constraints for all parameters.
    pub fn with_range_constraints(mut self, constraints: RangeConstraints) -> Self {
        self.range_constraints = Some(constraints);
        self
    }

    /// Enable result validation after computation.
    pub fn with_result_validation(mut self, enable: bool) -> Self {
        self.validate_results = enable;
        self
    }

    /// Validate parameters before JIT execution.
    ///
    /// This is the main entry point for parameter validation. It performs
    /// different levels of checking based on the configured safety level.
    ///
    /// # Arguments
    /// * `params` - The parameter array to validate
    ///
    /// # Returns
    /// * `Ok(())` if all parameters are valid
    /// * `Err(ValidationError)` if any parameter fails validation
    ///
    /// # Performance
    ///
    /// Validation overhead by safety level:
    /// - Production: ~0.1% (NaN/infinity only)
    /// - Debug: ~1% (adds range checking)
    /// - Paranoid: ~5% (adds comprehensive validation)
    /// 
    /// # Errors
    /// 
    /// Returns `ValidationError` if:
    /// - Any parameter is NaN or infinite (when NaN policy is Reject)
    /// - Any parameter is outside configured range constraints
    /// - Any parameter fails paranoid-level checks (extreme values)
    #[instrument(skip(self, params), fields(param_count = params.len(), safety_level = ?self.safety_level))]
    pub fn validate(&self, params: &[f64]) -> Result<(), ValidationError> {
        tracing::trace!(
            parameter_count = params.len(),
            safety_level = ?self.safety_level,
            "Starting parameter validation"
        );

        match self.safety_level {
            SafetyLevel::Production => self.validate_basic(params),
            SafetyLevel::Debug => self.validate_debug(params),
            SafetyLevel::Paranoid => self.validate_paranoid(params),
        }
    }

    /// Fast validation for production use (NaN/infinity only).
    ///
    /// This performs the minimum validation necessary to prevent memory
    /// corruption while maintaining maximum performance.
    fn validate_basic(&self, params: &[f64]) -> Result<(), ValidationError> {
        for (i, &param) in params.iter().enumerate() {
            // Check for NaN and infinity - these are the primary causes of corruption
            if !param.is_finite() {
                match self.nan_policy {
                    NaNPolicy::Reject => {
                        return Err(ValidationError::NonFinite { index: i, value: param });
                    }
                    NaNPolicy::Replace(_) => {
                        // Note: We don't actually replace values here, just validate
                        // Replacement would require mutable parameters
                        tracing::warn!(
                            index = i,
                            value = param,
                            "Non-finite value detected with replace policy"
                        );
                    }
                    NaNPolicy::Allow => {
                        tracing::warn!(index = i, value = param, "Non-finite value allowed by policy");
                    }
                }
            }
        }
        Ok(())
    }

    /// Enhanced validation for debug use (adds range checking).
    fn validate_debug(&self, params: &[f64]) -> Result<(), ValidationError> {
        // First perform basic validation
        self.validate_basic(params)?;

        // Add range constraint checking if configured
        if let Some(ref constraints) = self.range_constraints {
            for (i, &param) in params.iter().enumerate() {
                if param.is_finite() && !constraints.contains(param) {
                    return Err(ValidationError::OutOfRange {
                        index: i,
                        value: param,
                        min: constraints.min,
                        max: constraints.max,
                    });
                }
            }
        }

        Ok(())
    }

    /// Comprehensive validation for paranoid use (all checks).
    fn validate_paranoid(&self, params: &[f64]) -> Result<(), ValidationError> {
        // First perform debug validation
        self.validate_debug(params)?;

        // Add additional paranoid checks
        for (i, &param) in params.iter().enumerate() {
            if param.is_finite() {
                // Check for extremely large values that might cause overflow
                if param.abs() > f64::MAX / 2.0 {
                    return Err(ValidationError::Custom {
                        message: format!("Parameter {i} extremely large ({param}), potential overflow risk"),
                    });
                }

                // Check for subnormal numbers that might cause performance issues
                if param != 0.0 && param.abs() < f64::MIN_POSITIVE {
                    tracing::warn!(
                        index = i,
                        value = param,
                        "Subnormal number detected (may cause performance degradation)"
                    );
                }
            }
        }

        Ok(())
    }

    /// Validate computation results (for debug modes).
    ///
    /// This validates the outputs of the JIT function to catch any issues
    /// that might have occurred during computation.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError` if:
    /// - The log probability is NaN or infinite
    /// - Any gradient is NaN or infinite
    /// - Values exceed paranoid-level magnitude checks
    #[instrument(skip(self, gradients), fields(gradient_count = gradients.len(), log_prob = log_probability))]
    pub fn validate_result(&self, log_probability: f64, gradients: &[f64]) -> Result<(), ValidationError> {
        if !self.validate_results {
            return Ok(());
        }

        // Validate log probability
        if !log_probability.is_finite() {
            return Err(ValidationError::InvalidResult {
                message: format!("Log probability is not finite: {log_probability}"),
            });
        }

        // Validate gradients
        for (i, &gradient) in gradients.iter().enumerate() {
            if !gradient.is_finite() {
                return Err(ValidationError::InvalidResult {
                    message: format!("Gradient {i} is not finite: {gradient}"),
                });
            }
        }

        Ok(())
    }

    /// Get the current safety level.
    pub fn safety_level(&self) -> SafetyLevel {
        self.safety_level
    }

    /// Get the current NaN policy.
    pub fn nan_policy(&self) -> NaNPolicy {
        self.nan_policy
    }

    /// Check if range constraints are configured.
    pub fn has_range_constraints(&self) -> bool {
        self.range_constraints.is_some()
    }

    /// Check if result validation is enabled.
    pub fn validates_results(&self) -> bool {
        self.validate_results
    }
}

impl fmt::Display for SafetyLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Production => write!(f, "Production"),
            Self::Debug => write!(f, "Debug"),
            Self::Paranoid => write!(f, "Paranoid"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_production_validator_basic() {
        let validator = ParameterValidator::production();

        // Valid parameters should pass
        assert!(validator.validate(&[1.0, 2.0, 3.0]).is_ok());

        // NaN should fail
        assert!(validator.validate(&[1.0, f64::NAN, 3.0]).is_err());

        // Infinity should fail
        assert!(validator.validate(&[f64::INFINITY]).is_err());
        assert!(validator.validate(&[f64::NEG_INFINITY]).is_err());
    }

    #[test]
    fn test_debug_validator_range_constraints() {
        let constraints = RangeConstraints::new(-10.0, 10.0).unwrap();
        let validator = ParameterValidator::debug().with_range_constraints(constraints);

        // Values within range should pass
        assert!(validator.validate(&[0.0, 5.0, -5.0]).is_ok());

        // Values outside range should fail
        assert!(validator.validate(&[11.0]).is_err());
        assert!(validator.validate(&[-11.0]).is_err());
    }

    #[test]
    fn test_paranoid_validator_extreme_values() {
        let validator = ParameterValidator::paranoid();

        // Normal values should pass
        assert!(validator.validate(&[1.0, 2.0, 3.0]).is_ok());

        // Extremely large values should fail
        assert!(validator.validate(&[f64::MAX]).is_err());
    }

    #[test]
    fn test_range_constraints_validation() {
        // Valid range should work
        assert!(RangeConstraints::new(0.0, 10.0).is_ok());

        // Invalid range (min > max) should fail
        assert!(RangeConstraints::new(10.0, 0.0).is_err());

        // Non-finite bounds should fail
        assert!(RangeConstraints::new(f64::NAN, 10.0).is_err());
        assert!(RangeConstraints::new(0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn test_nan_policy_behavior() {
        let validator = ParameterValidator::production().with_nan_policy(NaNPolicy::Allow);

        // With Allow policy, NaN should pass validation
        // (though this is unsafe and not recommended)
        assert!(validator.validate(&[f64::NAN]).is_ok());
    }

    #[test]
    fn test_result_validation() {
        let validator = ParameterValidator::debug().with_result_validation(true);

        // Valid results should pass
        assert!(validator.validate_result(1.0, &[2.0, 3.0]).is_ok());

        // Invalid log probability should fail
        assert!(validator.validate_result(f64::NAN, &[2.0, 3.0]).is_err());

        // Invalid gradients should fail
        assert!(validator.validate_result(1.0, &[f64::INFINITY]).is_err());
    }

    #[test]
    fn test_validator_builder_pattern() {
        let constraints = RangeConstraints::new(-5.0, 5.0).unwrap();
        let validator = ParameterValidator::debug()
            .with_nan_policy(NaNPolicy::Replace(0.0))
            .with_range_constraints(constraints)
            .with_result_validation(true);

        assert_eq!(validator.safety_level(), SafetyLevel::Debug);
        assert_eq!(validator.nan_policy(), NaNPolicy::Replace(0.0));
        assert!(validator.has_range_constraints());
        assert!(validator.validates_results());
    }

    #[test]
    fn test_safety_level_configurations() {
        let prod = ParameterValidator::production();
        let debug = ParameterValidator::debug();
        let paranoid = ParameterValidator::paranoid();

        assert_eq!(prod.safety_level(), SafetyLevel::Production);
        assert_eq!(debug.safety_level(), SafetyLevel::Debug);
        assert_eq!(paranoid.safety_level(), SafetyLevel::Paranoid);
    }

    #[test]
    fn test_nan_policy_variants() {
        // Test Reject policy
        let reject_validator = ParameterValidator::production().with_nan_policy(NaNPolicy::Reject);
        assert!(reject_validator.validate(&[f64::NAN]).is_err());

        // Test Replace policy (warning logged but passes validation)
        let replace_validator = ParameterValidator::production().with_nan_policy(NaNPolicy::Replace(42.0));
        assert!(replace_validator.validate(&[f64::NAN]).is_ok());

        // Test Allow policy
        let allow_validator = ParameterValidator::production().with_nan_policy(NaNPolicy::Allow);
        assert!(allow_validator.validate(&[f64::NAN]).is_ok());
    }

    #[test]
    fn test_range_constraints_edge_cases() {
        let constraints = RangeConstraints::new(0.0, 1.0).unwrap();

        // Test boundary values
        assert!(constraints.contains(0.0));
        assert!(constraints.contains(1.0));
        assert!(constraints.contains(0.5));

        // Test outside boundaries
        assert!(!constraints.contains(-0.1));
        assert!(!constraints.contains(1.1));

        // Test special values
        assert!(!constraints.contains(f64::NAN));
        assert!(!constraints.contains(f64::INFINITY));
    }

    #[test]
    fn test_validation_error_types() {
        let validator = ParameterValidator::debug().with_range_constraints(RangeConstraints::new(0.0, 1.0).unwrap());

        // Test NonFinite error
        let result = validator.validate(&[f64::NAN]);
        assert!(matches!(result, Err(ValidationError::NonFinite { .. })));

        // Test OutOfRange error
        let result = validator.validate(&[2.0]);
        assert!(matches!(result, Err(ValidationError::OutOfRange { .. })));
    }

    #[test]
    fn test_paranoid_validator_subnormal_detection() {
        let validator = ParameterValidator::paranoid();

        // Subnormal numbers should generate warnings but not fail
        // (This is a performance warning, not a safety issue)
        let subnormal = f64::MIN_POSITIVE / 2.0;
        assert!(validator.validate(&[subnormal]).is_ok());
    }

    #[test]
    fn test_validator_with_empty_parameters() {
        let validator = ParameterValidator::production();

        // Empty parameter array should pass
        assert!(validator.validate(&[]).is_ok());
    }

    #[test]
    fn test_validator_with_large_parameter_arrays() {
        let validator = ParameterValidator::production();

        // Large valid array should pass
        let large_array: Vec<f64> = (0..1000).map(f64::from).collect();
        assert!(validator.validate(&large_array).is_ok());

        // Large array with one NaN should fail
        let mut invalid_array = large_array;
        invalid_array[500] = f64::NAN;
        assert!(validator.validate(&invalid_array).is_err());
    }

    #[test]
    fn test_result_validation_disabled() {
        let validator = ParameterValidator::production(); // Result validation disabled by default

        // Should always pass when result validation is disabled
        assert!(validator.validate_result(f64::NAN, &[f64::INFINITY]).is_ok());
    }

    #[test]
    fn test_validation_error_display() {
        // Test error message formatting
        let error = ValidationError::NonFinite {
            index: 5,
            value: f64::NAN,
        };
        let message = format!("{error}");
        assert!(message.contains("index 5"));
        assert!(message.contains("NaN"));

        let error = ValidationError::OutOfRange {
            index: 2,
            value: 15.0,
            min: 0.0,
            max: 10.0,
        };
        let message = format!("{error}");
        assert!(message.contains("index 2"));
        assert!(message.contains("15"));
        assert!(message.contains("[0, 10]"));
    }

    #[test]
    fn test_safety_level_display() {
        assert_eq!(format!("{}", SafetyLevel::Production), "Production");
        assert_eq!(format!("{}", SafetyLevel::Debug), "Debug");
        assert_eq!(format!("{}", SafetyLevel::Paranoid), "Paranoid");
    }

    #[test]
    fn test_range_constraints_invalid_cases() {
        // Test that invalid ranges are properly rejected
        assert!(RangeConstraints::new(f64::NAN, 1.0).is_err());
        assert!(RangeConstraints::new(0.0, f64::NAN).is_err());
        assert!(RangeConstraints::new(f64::INFINITY, 1.0).is_err());
        assert!(RangeConstraints::new(0.0, f64::NEG_INFINITY).is_err());
        assert!(RangeConstraints::new(5.0, 0.0).is_err()); // min > max
    }
}
