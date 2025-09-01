//! Logistic distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::LogisticFamily;
pub use aleator_distributions::LogisticParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

#[derive(Clone, Debug)]
pub struct Logistic {
    /// Location parameter (μ) - can be any real number
    pub location: TrackedValue,
    /// Scale parameter (s > 0)
    pub scale: TrackedValue,
}

impl Logistic {
    #[must_use]
    pub fn new(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        let location = location.into();
        let scale = scale.into();

        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            panic!("Scale must be positive, got {}", scale.as_f64());
        }

        Self { location, scale }
    }

    pub fn try_new(
        location: impl Into<TrackedValue>,
        scale: impl Into<TrackedValue>,
    ) -> Result<Self, DistributionError> {
        let location = location.into();
        let scale = scale.into();

        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {}",
                scale.as_f64()
            )));
        }

        Ok(Self { location, scale })
    }
}

impl HasDistributionFamily for Logistic {
    type Family = LogisticFamily;
}

impl Distribution for Logistic {
    type Value = TrackedValue;
    type Params = LogisticParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let location = self.location.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse transform method: F^(-1)(u) = μ + s * log(u/(1-u))
        let u = rng.f64();
        let sample = location + scale * (u / (1.0 - u)).ln();
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.location.is_immediate() && self.scale.is_immediate() {
            let x = value.as_f64();
            let location = self.location.as_f64();
            let scale = self.scale.as_f64();

            let z = (x - location) / scale;
            let exp_neg_z = (-z).exp();
            // log p(x) = -z - log(s) - 2*log(1 + exp(-z))
            let log_prob = -z - scale.ln() - 2.0 * (1.0 + exp_neg_z).ln();
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let z = (value - self.location) / self.scale;
            let neg_z = -z;
            let exp_neg_z = neg_z.unary_op(&crate::infrastructure::ir::Expr::Exp);
            let one_plus_exp = TrackedValue::immediate(1.0) + exp_neg_z;
            let log_scale = self.scale.unary_op(&crate::infrastructure::ir::Expr::Log);
            let log_one_plus_exp = one_plus_exp.unary_op(&crate::infrastructure::ir::Expr::Log);

            neg_z - log_scale - TrackedValue::immediate(2.0) * log_one_plus_exp
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(location), TrackedValueImpl::Immediate(scale)) =
            (self.location.0, self.scale.0)
        {
            let parameters = LogisticParams::try_new(location, scale)?;
            Ok(DistributionInfo {
                type_name: "Logistic",
                parameters,
                type_id: Some(type_ids::LOGISTIC),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Logistic"
    }
}

pub fn logistic(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Logistic {
    Logistic::new(location, scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastrand::Rng;

    #[test]
    fn test_logistic_creation() {
        let dist = Logistic::new(0.0, 1.0);
        assert_eq!(dist.location.as_f64(), 0.0);
        assert_eq!(dist.scale.as_f64(), 1.0);
    }

    #[test]
    #[should_panic(expected = "Scale must be positive")]
    fn test_logistic_invalid_scale() {
        Logistic::new(0.0, -1.0);
    }

    #[test]
    fn test_logistic_try_new() {
        assert!(Logistic::try_new(0.0, 1.0).is_ok());
        assert!(Logistic::try_new(0.0, -1.0).is_err());
    }

    #[test]
    fn test_logistic_sampling() {
        let dist = Logistic::new(0.0, 1.0);
        let mut rng = Rng::new();

        // Sample should be finite real numbers
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample.as_f64().is_finite());
        }
    }

    #[test]
    fn test_logistic_log_prob_immediate() {
        let dist = Logistic::new(0.0, 1.0);

        // Test various values
        let log_prob_zero = dist.log_prob(TrackedValue::immediate(0.0));
        assert!(log_prob_zero.as_f64().is_finite());

        let log_prob_pos = dist.log_prob(TrackedValue::immediate(1.0));
        assert!(log_prob_pos.as_f64().is_finite());

        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert!(log_prob_neg.as_f64().is_finite());
    }

    #[test]
    fn test_logistic_symmetry() {
        let dist = Logistic::new(0.0, 1.0);

        // Logistic distribution should be symmetric around location
        let log_prob_pos = dist.log_prob(TrackedValue::immediate(1.0));
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));

        // Should be approximately equal due to symmetry
        assert!((log_prob_pos.as_f64() - log_prob_neg.as_f64()).abs() < 1e-10);
    }

    #[test]
    fn test_logistic_dist_info() {
        let dist = Logistic::new(0.0, 1.0);
        let info = dist.dist_info().unwrap();
        assert_eq!(info.type_name, "Logistic");
    }

    #[test]
    fn test_logistic_factory() {
        let dist = logistic(2.0, 0.5);
        assert_eq!(dist.location.as_f64(), 2.0);
        assert_eq!(dist.scale.as_f64(), 0.5);
    }
}
