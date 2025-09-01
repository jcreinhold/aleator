//! Negative binomial distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::NegativeBinomialFamily;
pub use aleator_distributions::NegativeBinomialParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

#[derive(Clone, Debug)]
pub struct NegativeBinomial {
    /// Number of successes required (r > 0)
    pub r: TrackedValue,
    /// Probability of success in each trial (0 < p ≤ 1)
    pub p: TrackedValue,
}

impl NegativeBinomial {
    #[must_use]
    pub fn new(r: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Self {
        let r = r.into();
        let p = p.into();

        if r.is_immediate() && r.as_f64() <= 0.0 {
            panic!("Number of successes r must be positive, got {}", r.as_f64());
        }

        if p.is_immediate() {
            let p_val = p.as_f64();
            if p_val <= 0.0 || p_val > 1.0 {
                panic!("Probability must be in (0, 1], got {}", p_val);
            }
        }

        Self { r, p }
    }

    pub fn try_new(r: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let r = r.into();
        let p = p.into();

        if r.is_immediate() && r.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Number of successes r must be positive, got {}",
                r.as_f64()
            )));
        }

        if p.is_immediate() {
            let p_val = p.as_f64();
            if p_val <= 0.0 || p_val > 1.0 {
                return Err(DistributionError::InvalidParameter(format!(
                    "Probability must be in (0, 1], got {}",
                    p_val
                )));
            }
        }

        Ok(Self { r, p })
    }
}

impl HasDistributionFamily for NegativeBinomial {
    type Family = NegativeBinomialFamily;
}

impl Distribution for NegativeBinomial {
    type Value = TrackedValue;
    type Params = NegativeBinomialParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let r = self.r.as_f64();
        let p = self.p.as_f64();

        // Use Gamma-Poisson mixture representation
        // If X ~ Gamma(r, (1-p)/p) and Y ~ Poisson(X), then Y ~ NegBin(r, p)
        let shape = r;
        let scale = (1.0 - p) / p;
        let lambda = aleator_distributions::sampling::gamma_with_rng(shape, scale, rng);

        // Sample from Poisson(lambda) using Knuth algorithm
        let mut k = 0.0;
        let mut prod = 1.0;
        let e_neg_lambda = (-lambda).exp();

        loop {
            prod *= rng.f64();
            if prod < e_neg_lambda {
                break;
            }
            k += 1.0;
        }

        TrackedValue::immediate(k)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.r.is_immediate() && self.p.is_immediate() {
            let k = value.as_f64();
            let r = self.r.as_f64();
            let p = self.p.as_f64();

            // Check for invalid values
            if k < 0.0 || k.fract() != 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            if r <= 0.0 || p <= 0.0 || p > 1.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log P(X = k) = log Γ(r + k) - log Γ(r) - log k! + r * log(p) + k * log(1 - p)
            let log_gamma_r_plus_k = aleator_math::log_gamma(r + k);
            let log_gamma_r = aleator_math::log_gamma(r);
            let log_factorial_k = aleator_math::log_gamma(k + 1.0);

            let log_prob = log_gamma_r_plus_k - log_gamma_r - log_factorial_k + r * p.ln() + k * (1.0 - p).ln();

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let r_plus_k = self.r + value;
            let log_gamma_r_plus_k = r_plus_k.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_gamma_r = self.r.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let k_plus_one = value + TrackedValue::immediate(1.0);
            let log_factorial_k = k_plus_one.unary_op(&crate::infrastructure::ir::Expr::LogGamma);

            let log_p = self.p.unary_op(&crate::infrastructure::ir::Expr::Log);
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            let log_one_minus_p = one_minus_p.unary_op(&crate::infrastructure::ir::Expr::Log);

            log_gamma_r_plus_k - log_gamma_r - log_factorial_k + self.r * log_p + value * log_one_minus_p
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(r), TrackedValueImpl::Immediate(p)) = (self.r.0, self.p.0) {
            let parameters = NegativeBinomialParams::try_new(r, p)?;
            Ok(DistributionInfo {
                type_name: "NegativeBinomial",
                parameters,
                type_id: Some(type_ids::NEGATIVE_BINOMIAL),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "NegativeBinomial"
    }
}

pub fn negative_binomial(r: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> NegativeBinomial {
    NegativeBinomial::new(r, p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastrand::Rng;

    #[test]
    fn test_negative_binomial_creation() {
        let dist = NegativeBinomial::new(5.0, 0.3);
        assert_eq!(dist.r.as_f64(), 5.0);
        assert_eq!(dist.p.as_f64(), 0.3);
    }

    #[test]
    #[should_panic(expected = "must be positive")]
    fn test_negative_binomial_invalid_r() {
        NegativeBinomial::new(0.0, 0.3);
    }

    #[test]
    #[should_panic(expected = "must be in (0, 1]")]
    fn test_negative_binomial_invalid_p_zero() {
        NegativeBinomial::new(5.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "must be in (0, 1]")]
    fn test_negative_binomial_invalid_p_too_large() {
        NegativeBinomial::new(5.0, 1.1);
    }

    #[test]
    fn test_negative_binomial_try_new() {
        assert!(NegativeBinomial::try_new(5.0, 0.3).is_ok());
        assert!(NegativeBinomial::try_new(5.0, 1.0).is_ok());
        assert!(NegativeBinomial::try_new(0.0, 0.3).is_err());
        assert!(NegativeBinomial::try_new(5.0, 0.0).is_err());
        assert!(NegativeBinomial::try_new(5.0, 1.1).is_err());
    }

    #[test]
    fn test_negative_binomial_sampling() {
        let dist = NegativeBinomial::new(3.0, 0.4);
        let mut rng = Rng::new();

        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            let k = sample.as_f64();
            assert!(k >= 0.0);
            assert_eq!(k.fract(), 0.0); // Should be integer
        }
    }

    #[test]
    fn test_negative_binomial_log_prob_immediate() {
        let dist = NegativeBinomial::new(3.0, 0.4);

        // Test valid values
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        assert!(log_prob_0.as_f64().is_finite());

        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        assert!(log_prob_1.as_f64().is_finite());

        // Test invalid values
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert!(log_prob_neg.as_f64().is_infinite() && log_prob_neg.as_f64() < 0.0);

        let log_prob_frac = dist.log_prob(TrackedValue::immediate(1.5));
        assert!(log_prob_frac.as_f64().is_infinite() && log_prob_frac.as_f64() < 0.0);
    }

    #[test]
    fn test_negative_binomial_geometric_special_case() {
        // NegBin(1, p) should be equivalent to Geometric(p)
        let nb_dist = NegativeBinomial::new(1.0, 0.3);

        // Test a few values
        let log_prob_0 = nb_dist.log_prob(TrackedValue::immediate(0.0));
        let log_prob_1 = nb_dist.log_prob(TrackedValue::immediate(1.0));
        let log_prob_2 = nb_dist.log_prob(TrackedValue::immediate(2.0));

        // Expected log probabilities for Geometric(0.3)
        let expected_0 = (0.3_f64).ln();
        let expected_1 = (0.7_f64).ln() + (0.3_f64).ln();
        let expected_2 = 2.0 * (0.7_f64).ln() + (0.3_f64).ln();

        assert!((log_prob_0.as_f64() - expected_0).abs() < 1e-10);
        assert!((log_prob_1.as_f64() - expected_1).abs() < 1e-10);
        assert!((log_prob_2.as_f64() - expected_2).abs() < 1e-10);
    }

    #[test]
    fn test_negative_binomial_dist_info() {
        let dist = NegativeBinomial::new(3.0, 0.4);
        let info = dist.dist_info().unwrap();
        assert_eq!(info.type_name, "NegativeBinomial");
    }

    #[test]
    fn test_negative_binomial_factory() {
        let dist = negative_binomial(10.0, 0.2);
        assert_eq!(dist.r.as_f64(), 10.0);
        assert_eq!(dist.p.as_f64(), 0.2);
    }

    #[test]
    fn test_negative_binomial_expected_properties() {
        // For NegBin(r, p), expected value is r * (1-p) / p
        let r = 5.0;
        let p = 0.4;
        let dist = NegativeBinomial::new(r, p);
        let mut rng = Rng::with_seed(42);

        let mut sum = 0.0;
        let n_samples = 10000;

        for _ in 0..n_samples {
            let sample = dist.sample(&mut rng);
            sum += sample.as_f64();
        }

        let mean = sum / n_samples as f64;
        let expected_mean = r * (1.0 - p) / p; // 5.0 * 0.6 / 0.4 = 7.5

        // Allow some variance
        assert!((mean - expected_mean).abs() < 0.5);
    }
}
