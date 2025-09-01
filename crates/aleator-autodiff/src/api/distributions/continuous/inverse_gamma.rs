//! Inverse Gamma distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::InverseGammaFamily;
pub use aleator_distributions::InverseGammaParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

#[derive(Clone, Debug)]
pub struct InverseGamma {
    /// Shape parameter (α > 0)
    pub shape: TrackedValue,
    /// Rate parameter (β > 0) - note: rate parameterization, not scale
    pub rate: TrackedValue,
}

impl InverseGamma {
    #[must_use]
    pub fn new(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Self {
        let shape = shape.into();
        let rate = rate.into();

        if shape.is_immediate() && shape.as_f64() <= 0.0 {
            panic!("Shape must be positive, got {}", shape.as_f64());
        }
        if rate.is_immediate() && rate.as_f64() <= 0.0 {
            panic!("Rate must be positive, got {}", rate.as_f64());
        }

        Self { shape, rate }
    }

    pub fn try_new(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let shape = shape.into();
        let rate = rate.into();

        if shape.is_immediate() && shape.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {}",
                shape.as_f64()
            )));
        }
        if rate.is_immediate() && rate.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {}",
                rate.as_f64()
            )));
        }

        Ok(Self { shape, rate })
    }
}

impl HasDistributionFamily for InverseGamma {
    type Family = InverseGammaFamily;
}

impl Distribution for InverseGamma {
    type Value = TrackedValue;
    type Params = InverseGammaParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let shape = self.shape.as_f64();
        let rate = self.rate.as_f64();

        // Sample from InverseGamma via 1/Gamma relationship
        // If X ~ Gamma(α, β), then 1/X ~ InverseGamma(α, β)
        let gamma_sample = aleator_distributions::sampling::gamma_with_rng(shape, 1.0 / rate, rng);
        TrackedValue::immediate(1.0 / gamma_sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.shape.is_immediate() && self.rate.is_immediate() {
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let rate = self.rate.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log p(x) = α*log(β) - log(Γ(α)) - (α+1)*log(x) - β/x
            let log_prob = shape * rate.ln() - aleator_math::log_gamma(shape) - (shape + 1.0) * x.ln() - rate / x;
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let log_x = value.unary_op(&crate::infrastructure::ir::Expr::Log);
            let inv_x = TrackedValue::immediate(1.0) / value;
            let log_rate = self.rate.unary_op(&crate::infrastructure::ir::Expr::Log);
            let lgamma_shape = self.shape.unary_op(&crate::infrastructure::ir::Expr::LogGamma);

            self.shape * log_rate
                - lgamma_shape
                - (self.shape + TrackedValue::immediate(1.0)) * log_x
                - self.rate * inv_x
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(shape), TrackedValueImpl::Immediate(rate)) = (self.shape.0, self.rate.0) {
            let parameters = InverseGammaParams::try_new(shape, rate)?;
            Ok(DistributionInfo {
                type_name: "InverseGamma",
                parameters,
                type_id: Some(type_ids::INVERSE_GAMMA),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "InverseGamma"
    }
}

pub fn inverse_gamma(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> InverseGamma {
    InverseGamma::new(shape, rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastrand::Rng;

    #[test]
    fn test_inverse_gamma_creation() {
        let dist = InverseGamma::new(2.0, 1.0);
        assert_eq!(dist.shape.as_f64(), 2.0);
        assert_eq!(dist.rate.as_f64(), 1.0);
    }

    #[test]
    #[should_panic(expected = "Shape must be positive")]
    fn test_inverse_gamma_invalid_shape() {
        InverseGamma::new(-1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "Rate must be positive")]
    fn test_inverse_gamma_invalid_rate() {
        InverseGamma::new(1.0, -1.0);
    }

    #[test]
    fn test_inverse_gamma_try_new() {
        assert!(InverseGamma::try_new(2.0, 1.0).is_ok());
        assert!(InverseGamma::try_new(-1.0, 1.0).is_err());
        assert!(InverseGamma::try_new(1.0, -1.0).is_err());
    }

    #[test]
    fn test_inverse_gamma_sampling() {
        let dist = InverseGamma::new(2.0, 1.0);
        let mut rng = Rng::new();

        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample.as_f64() > 0.0);
        }
    }

    #[test]
    fn test_inverse_gamma_log_prob_immediate() {
        let dist = InverseGamma::new(2.0, 1.0);

        // Test positive value
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        assert!(log_prob.as_f64().is_finite());

        // Test zero/negative values
        let log_prob_zero = dist.log_prob(TrackedValue::immediate(0.0));
        assert!(log_prob_zero.as_f64().is_infinite() && log_prob_zero.as_f64() < 0.0);
    }

    #[test]
    fn test_inverse_gamma_dist_info() {
        let dist = InverseGamma::new(2.0, 1.0);
        let info = dist.dist_info().unwrap();
        assert_eq!(info.type_name, "InverseGamma");
    }

    #[test]
    fn test_inverse_gamma_factory() {
        let dist = inverse_gamma(2.0, 1.0);
        assert_eq!(dist.shape.as_f64(), 2.0);
        assert_eq!(dist.rate.as_f64(), 1.0);
    }
}
