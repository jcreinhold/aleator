//! Categorical distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::TrackedValue;
use crate::infrastructure::distributions::CategoricalFamily;
pub use aleator_distributions::CategoricalParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

#[derive(Clone, Debug)]
pub struct Categorical {
    /// Probabilities for each category
    pub probs: Vec<TrackedValue>,
    /// Cached cumulative probabilities for efficient sampling (when all probs are immediate)
    cumulative: Option<Vec<f64>>,
}

impl Categorical {
    #[must_use]
    pub fn new(probs: Vec<impl Into<TrackedValue>>) -> Self {
        let probs: Vec<TrackedValue> = probs.into_iter().map(std::convert::Into::into).collect();

        if probs.is_empty() {
            panic!("Categorical distribution requires at least one probability");
        }

        // Check for negative probabilities if immediate
        for (i, prob) in probs.iter().enumerate() {
            if prob.is_immediate() && prob.as_f64() < 0.0 {
                panic!("Probability at index {} must be non-negative, got {}", i, prob.as_f64());
            }
        }

        let cumulative = if probs.iter().all(|p| p.is_immediate()) {
            Some(Self::compute_cumulative(&probs))
        } else {
            None
        };

        Self { probs, cumulative }
    }

    pub fn try_new(probs: Vec<impl Into<TrackedValue>>) -> Result<Self, DistributionError> {
        let probs: Vec<TrackedValue> = probs.into_iter().map(std::convert::Into::into).collect();

        if probs.is_empty() {
            return Err(DistributionError::InvalidParameter(
                "Categorical distribution requires at least one probability".to_string(),
            ));
        }

        // Check for negative probabilities if immediate
        for (i, prob) in probs.iter().enumerate() {
            if prob.is_immediate() && prob.as_f64() < 0.0 {
                return Err(DistributionError::InvalidParameter(format!(
                    "Probability at index {} must be non-negative, got {}",
                    i,
                    prob.as_f64()
                )));
            }
        }

        let cumulative = if probs.iter().all(|p| p.is_immediate()) {
            Some(Self::compute_cumulative(&probs))
        } else {
            None
        };

        Ok(Self { probs, cumulative })
    }

    fn compute_cumulative(probs: &[TrackedValue]) -> Vec<f64> {
        let mut cumulative = Vec::with_capacity(probs.len());
        let mut sum = 0.0;

        for prob in probs {
            sum += prob.as_f64();
            cumulative.push(sum);
        }

        // Normalize
        if sum > 0.0 {
            for c in &mut cumulative {
                *c /= sum;
            }
        }

        cumulative
    }
}

impl HasDistributionFamily for Categorical {
    type Family = CategoricalFamily;
}

impl Distribution for Categorical {
    type Value = TrackedValue;
    type Params = CategoricalParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        if let Some(ref cumulative) = self.cumulative {
            // Fast path: use precomputed cumulative probabilities
            let u = rng.f64();

            let idx = cumulative
                .binary_search_by(|&c| {
                    if c < u {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Greater
                    }
                })
                .unwrap_or_else(|i| i);

            TrackedValue::immediate(idx as f64)
        } else {
            // Fallback: compute probabilities on the fly
            let probs: Vec<f64> = self.probs.iter().map(|p| p.as_f64()).collect();
            let sum: f64 = probs.iter().sum();

            if sum <= 0.0 {
                return TrackedValue::immediate(0.0);
            }

            let u = rng.f64() * sum;
            let mut cumsum = 0.0;

            for (i, &prob) in probs.iter().enumerate() {
                cumsum += prob;
                if u <= cumsum {
                    return TrackedValue::immediate(i as f64);
                }
            }

            // Fallback to last category
            TrackedValue::immediate((probs.len() - 1) as f64)
        }
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        // The observed value must be an immediate integer (category index)
        if !value.is_immediate() {
            return TrackedValue::immediate(f64::NEG_INFINITY);
        }

        let idx = value.as_f64();
        if idx < 0.0 || idx.fract() != 0.0 || (idx as usize) >= self.probs.len() {
            return TrackedValue::immediate(f64::NEG_INFINITY);
        }

        let idx = idx as usize;

        // Check if all probabilities are immediate values
        if self.probs.iter().all(|p| p.is_immediate()) {
            // Fast path: all probabilities are immediate
            let prob = self.probs[idx].as_f64();
            let sum: f64 = self.probs.iter().map(|p| p.as_f64()).sum();

            if sum <= 0.0 || prob <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            TrackedValue::immediate((prob / sum).ln())
        } else {
            // Graph-based computation
            let prob = self.probs[idx];
            let sum = self
                .probs
                .iter()
                .copied()
                .reduce(|a, b| a + b)
                .unwrap_or_else(|| TrackedValue::immediate(0.0));

            let normalized_prob = prob / sum;
            normalized_prob.unary_op(&crate::infrastructure::ir::Expr::Log)
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        // For categorical, we need all probabilities to be immediate values
        if self.probs.iter().all(|p| p.is_immediate()) {
            let probs: Vec<f64> = self.probs.iter().map(|p| p.as_f64()).collect();
            let parameters = CategoricalParams::try_new(&probs)?;
            Ok(DistributionInfo {
                type_name: "Categorical",
                parameters,
                type_id: Some(type_ids::CATEGORICAL),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Categorical"
    }
}

pub fn categorical(probs: Vec<impl Into<TrackedValue>>) -> Categorical {
    Categorical::new(probs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastrand::Rng;

    #[test]
    fn test_categorical_creation() {
        let dist = Categorical::new(vec![0.3, 0.4, 0.3]);
        assert_eq!(dist.probs.len(), 3);
    }

    #[test]
    #[should_panic(expected = "at least one probability")]
    fn test_categorical_empty_probs() {
        Categorical::new(Vec::<f64>::new());
    }

    #[test]
    #[should_panic(expected = "must be non-negative")]
    fn test_categorical_negative_prob() {
        Categorical::new(vec![0.5, -0.2, 0.7]);
    }

    #[test]
    fn test_categorical_try_new() {
        assert!(Categorical::try_new(vec![0.3, 0.4, 0.3]).is_ok());
        assert!(Categorical::try_new(Vec::<f64>::new()).is_err());
        assert!(Categorical::try_new(vec![0.5, -0.2, 0.7]).is_err());
    }

    #[test]
    fn test_categorical_sampling() {
        let dist = Categorical::new(vec![0.0, 1.0, 0.0]);
        let mut rng = Rng::new();

        // Should always sample category 1
        for _ in 0..10 {
            let sample = dist.sample(&mut rng);
            assert_eq!(sample.as_f64(), 1.0);
        }
    }

    #[test]
    fn test_categorical_log_prob_immediate() {
        let dist = Categorical::new(vec![0.2, 0.3, 0.5]);

        // Test valid categories
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        assert!((log_prob_0.as_f64() - (0.2_f64).ln()).abs() < 1e-10);

        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        assert!((log_prob_1.as_f64() - (0.3_f64).ln()).abs() < 1e-10);

        let log_prob_2 = dist.log_prob(TrackedValue::immediate(2.0));
        assert!((log_prob_2.as_f64() - (0.5_f64).ln()).abs() < 1e-10);

        // Test invalid category
        let log_prob_invalid = dist.log_prob(TrackedValue::immediate(3.0));
        assert!(log_prob_invalid.as_f64().is_infinite() && log_prob_invalid.as_f64() < 0.0);

        // Test fractional index
        let log_prob_frac = dist.log_prob(TrackedValue::immediate(1.5));
        assert!(log_prob_frac.as_f64().is_infinite() && log_prob_frac.as_f64() < 0.0);
    }

    #[test]
    fn test_categorical_normalization() {
        // Test with unnormalized probabilities
        let dist = Categorical::new(vec![1.0, 2.0, 3.0]);

        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        let log_prob_2 = dist.log_prob(TrackedValue::immediate(2.0));

        // Should be normalized: 1/6, 2/6, 3/6
        assert!((log_prob_0.as_f64() - (1.0 / 6.0_f64).ln()).abs() < 1e-10);
        assert!((log_prob_1.as_f64() - (2.0 / 6.0_f64).ln()).abs() < 1e-10);
        assert!((log_prob_2.as_f64() - (3.0 / 6.0_f64).ln()).abs() < 1e-10);
    }

    #[test]
    fn test_categorical_dist_info() {
        let dist = Categorical::new(vec![0.2, 0.3, 0.5]);
        let info = dist.dist_info().unwrap();
        assert_eq!(info.type_name, "Categorical");
    }

    #[test]
    fn test_categorical_factory() {
        let dist = categorical(vec![0.25, 0.25, 0.25, 0.25]);
        assert_eq!(dist.probs.len(), 4);
    }
}
