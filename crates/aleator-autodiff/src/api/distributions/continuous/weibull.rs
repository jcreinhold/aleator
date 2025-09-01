//! Weibull distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::WeibullFamily;
pub use aleator_distributions::WeibullParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

#[derive(Clone, Debug)]
pub struct Weibull {
    /// Shape parameter (k > 0)
    pub shape: TrackedValue,
    /// Scale parameter (λ > 0)
    pub scale: TrackedValue,
}

impl Weibull {
    #[must_use]
    pub fn new(shape: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        let shape = shape.into();
        let scale = scale.into();

        if shape.is_immediate() && shape.as_f64() <= 0.0 {
            panic!("Shape must be positive, got {}", shape.as_f64());
        }
        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            panic!("Scale must be positive, got {}", scale.as_f64());
        }

        Self { shape, scale }
    }

    pub fn try_new(shape: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let shape = shape.into();
        let scale = scale.into();

        if shape.is_immediate() && shape.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {}",
                shape.as_f64()
            )));
        }
        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {}",
                scale.as_f64()
            )));
        }

        Ok(Self { shape, scale })
    }
}

impl HasDistributionFamily for Weibull {
    type Family = WeibullFamily;
}

impl Distribution for Weibull {
    type Value = TrackedValue;
    type Params = WeibullParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let shape = self.shape.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse transform method: F^(-1)(u) = λ * (-ln(1-u))^(1/k)
        let u = rng.f64();
        let sample = scale * (-u.ln()).powf(1.0 / shape);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.shape.is_immediate() && self.scale.is_immediate() {
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let scale = self.scale.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log p(x) = log(k) - log(λ) + (k-1)*log(x/λ) - (x/λ)^k
            let x_over_scale = x / scale;
            let log_prob = shape.ln() - scale.ln() + (shape - 1.0) * x_over_scale.ln() - x_over_scale.powf(shape);
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let x_over_scale = value / self.scale;
            let log_x_over_scale = x_over_scale.unary_op(&crate::infrastructure::ir::Expr::Log);
            let x_over_scale_pow_k = x_over_scale.binary_op(self.shape, &crate::infrastructure::ir::Expr::Pow);
            let log_shape = self.shape.unary_op(&crate::infrastructure::ir::Expr::Log);
            let log_scale = self.scale.unary_op(&crate::infrastructure::ir::Expr::Log);

            log_shape - log_scale + (self.shape - TrackedValue::immediate(1.0)) * log_x_over_scale - x_over_scale_pow_k
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(shape), TrackedValueImpl::Immediate(scale)) = (self.shape.0, self.scale.0) {
            let parameters = WeibullParams::try_new(shape, scale)?;
            Ok(DistributionInfo {
                type_name: "Weibull",
                parameters,
                type_id: Some(type_ids::WEIBULL),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Weibull"
    }
}

pub fn weibull(shape: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Weibull {
    Weibull::new(shape, scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastrand::Rng;

    #[test]
    fn test_weibull_creation() {
        let dist = Weibull::new(2.0, 1.0);
        assert_eq!(dist.shape.as_f64(), 2.0);
        assert_eq!(dist.scale.as_f64(), 1.0);
    }

    #[test]
    #[should_panic(expected = "Shape must be positive")]
    fn test_weibull_invalid_shape() {
        Weibull::new(-1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "Scale must be positive")]
    fn test_weibull_invalid_scale() {
        Weibull::new(1.0, -1.0);
    }

    #[test]
    fn test_weibull_try_new() {
        assert!(Weibull::try_new(2.0, 1.0).is_ok());
        assert!(Weibull::try_new(-1.0, 1.0).is_err());
        assert!(Weibull::try_new(1.0, -1.0).is_err());
    }

    #[test]
    fn test_weibull_sampling() {
        let dist = Weibull::new(2.0, 1.0);
        let mut rng = Rng::new();

        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample.as_f64() > 0.0);
            assert!(sample.as_f64().is_finite());
        }
    }

    #[test]
    fn test_weibull_log_prob_immediate() {
        let dist = Weibull::new(2.0, 1.0);

        // Test positive value
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        assert!(log_prob.as_f64().is_finite());

        // Test zero/negative values
        let log_prob_zero = dist.log_prob(TrackedValue::immediate(0.0));
        assert!(log_prob_zero.as_f64().is_infinite() && log_prob_zero.as_f64() < 0.0);
    }

    #[test]
    fn test_weibull_exponential_special_case() {
        // Weibull(1, λ) is equivalent to Exponential(1/λ)
        let weibull = Weibull::new(1.0, 2.0);

        // For shape = 1, log_prob should simplify to exponential form
        let log_prob = weibull.log_prob(TrackedValue::immediate(1.0));

        // log p(x) = -log(λ) - x/λ for exponential
        let expected = -(2.0_f64.ln()) - (1.0 / 2.0);
        assert!((log_prob.as_f64() - expected).abs() < 1e-10);
    }

    #[test]
    fn test_weibull_dist_info() {
        let dist = Weibull::new(2.0, 1.0);
        let info = dist.dist_info().unwrap();
        assert_eq!(info.type_name, "Weibull");
    }

    #[test]
    fn test_weibull_factory() {
        let dist = weibull(3.0, 2.0);
        assert_eq!(dist.shape.as_f64(), 3.0);
        assert_eq!(dist.scale.as_f64(), 2.0);
    }
}
