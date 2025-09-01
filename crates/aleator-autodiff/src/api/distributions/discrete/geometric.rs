//! Geometric distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::GeometricFamily;
pub use aleator_distributions::GeometricParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

#[derive(Clone, Debug)]
pub struct Geometric {
    /// Probability of success (0 < p ≤ 1)
    pub p: TrackedValue,
}

impl Geometric {
    #[must_use]
    pub fn new(p: impl Into<TrackedValue>) -> Self {
        let p = p.into();

        if p.is_immediate() {
            let p_val = p.as_f64();
            if p_val <= 0.0 || p_val > 1.0 {
                panic!("Probability must be in (0, 1], got {}", p_val);
            }
        }

        Self { p }
    }

    pub fn try_new(p: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let p = p.into();

        if p.is_immediate() {
            let p_val = p.as_f64();
            if p_val <= 0.0 || p_val > 1.0 {
                return Err(DistributionError::InvalidParameter(format!(
                    "Probability must be in (0, 1], got {}",
                    p_val
                )));
            }
        }

        Ok(Self { p })
    }
}

impl HasDistributionFamily for Geometric {
    type Family = GeometricFamily;
}

impl Distribution for Geometric {
    type Value = TrackedValue;
    type Params = GeometricParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let p = self.p.as_f64();

        // Use inverse transform method
        // F^(-1)(u) = floor(log(u) / log(1-p))
        let u = rng.f64();
        let sample = if p >= 1.0 {
            0.0
        } else {
            (u.ln() / (1.0 - p).ln()).floor()
        };
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.p.is_immediate() {
            let k = value.as_f64();
            let p = self.p.as_f64();

            // Check for invalid values
            if k < 0.0 || k.fract() != 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            if p <= 0.0 || p > 1.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log P(X = k) = k * log(1 - p) + log(p)
            let log_prob = if p >= 1.0 {
                if k == 0.0 { 0.0 } else { f64::NEG_INFINITY }
            } else {
                k * (1.0 - p).ln() + p.ln()
            };
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            let log_one_minus_p = one_minus_p.unary_op(&crate::infrastructure::ir::Expr::Log);
            let log_p = self.p.unary_op(&crate::infrastructure::ir::Expr::Log);

            value * log_one_minus_p + log_p
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let TrackedValueImpl::Immediate(p) = self.p.0 {
            let parameters = GeometricParams::try_new(p)?;
            Ok(DistributionInfo {
                type_name: "Geometric",
                parameters,
                type_id: Some(type_ids::GEOMETRIC),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Geometric"
    }
}

pub fn geometric(p: impl Into<TrackedValue>) -> Geometric {
    Geometric::new(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastrand::Rng;

    #[test]
    fn test_geometric_creation() {
        let dist = Geometric::new(0.3);
        assert_eq!(dist.p.as_f64(), 0.3);
    }

    #[test]
    #[should_panic(expected = "must be in (0, 1]")]
    fn test_geometric_invalid_p_zero() {
        Geometric::new(0.0);
    }

    #[test]
    #[should_panic(expected = "must be in (0, 1]")]
    fn test_geometric_invalid_p_too_large() {
        Geometric::new(1.1);
    }

    #[test]
    fn test_geometric_try_new() {
        assert!(Geometric::try_new(0.3).is_ok());
        assert!(Geometric::try_new(1.0).is_ok());
        assert!(Geometric::try_new(0.0).is_err());
        assert!(Geometric::try_new(1.1).is_err());
    }

    #[test]
    fn test_geometric_sampling() {
        let dist = Geometric::new(0.5);
        let mut rng = Rng::new();

        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            let k = sample.as_f64();
            assert!(k >= 0.0);
            assert_eq!(k.fract(), 0.0); // Should be integer
        }
    }

    #[test]
    fn test_geometric_log_prob_immediate() {
        let dist = Geometric::new(0.3);

        // Test valid values
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        assert!((log_prob_0.as_f64() - (0.3_f64).ln()).abs() < 1e-10);

        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        let expected_1 = 1.0 * (0.7_f64).ln() + (0.3_f64).ln();
        assert!((log_prob_1.as_f64() - expected_1).abs() < 1e-10);

        // Test invalid values
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert!(log_prob_neg.as_f64().is_infinite() && log_prob_neg.as_f64() < 0.0);

        let log_prob_frac = dist.log_prob(TrackedValue::immediate(1.5));
        assert!(log_prob_frac.as_f64().is_infinite() && log_prob_frac.as_f64() < 0.0);
    }

    #[test]
    fn test_geometric_p_equals_one() {
        let dist = Geometric::new(1.0);

        // With p = 1, should always get k = 0
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        assert_eq!(log_prob_0.as_f64(), 0.0);

        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        assert!(log_prob_1.as_f64().is_infinite() && log_prob_1.as_f64() < 0.0);
    }

    #[test]
    fn test_geometric_dist_info() {
        let dist = Geometric::new(0.3);
        let info = dist.dist_info().unwrap();
        assert_eq!(info.type_name, "Geometric");
    }

    #[test]
    fn test_geometric_factory() {
        let dist = geometric(0.25);
        assert_eq!(dist.p.as_f64(), 0.25);
    }

    #[test]
    fn test_geometric_expected_properties() {
        // For geometric distribution with p = 0.5, expected value is (1-p)/p = 1
        let dist = Geometric::new(0.5);
        let mut rng = Rng::with_seed(42);

        let mut sum = 0.0;
        let n_samples = 10000;

        for _ in 0..n_samples {
            let sample = dist.sample(&mut rng);
            sum += sample.as_f64();
        }

        let mean = sum / n_samples as f64;
        // Should be approximately 1.0, allow some variance
        assert!((mean - 1.0).abs() < 0.1);
    }
}
