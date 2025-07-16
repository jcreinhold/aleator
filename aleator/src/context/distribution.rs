//! Distribution trait and implementations for context-based sampling.

use super::trace::DistributionInfo;
use crate::scalar::Scalar;
use rand::RngCore;

/// Trait for distributions that can be used with the context system.
///
/// This trait bridges between aleator-core distributions and the context system,
/// providing additional metadata needed for trace recording.
pub trait Distribution<S: Scalar> {
    /// Sample from the distribution using the provided RNG.
    fn sample<R: RngCore>(&self, rng: &mut R) -> S;

    /// Compute the log probability of a value under this distribution.
    fn log_prob(&self, value: S) -> S;

    /// Get distribution information for trace recording.
    fn dist_info(&self) -> DistributionInfo;
}

// Implementations for aleator-core distributions

impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Normal {
    fn sample<R: RngCore>(&self, rng: &mut R) -> S {
        S::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: S) -> S {
        S::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &value.to_f64(),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Parameters are not accessible from the distribution struct
        DistributionInfo::new("Normal", vec![])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Beta {
    fn sample<R: RngCore>(&self, rng: &mut R) -> S {
        S::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: S) -> S {
        S::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &value.to_f64(),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Parameters are not accessible from the distribution struct
        DistributionInfo::new("Beta", vec![])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Uniform {
    fn sample<R: RngCore>(&self, rng: &mut R) -> S {
        S::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: S) -> S {
        S::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &value.to_f64(),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Parameters are not accessible from the distribution struct
        DistributionInfo::new("Uniform", vec![])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::discrete::Bernoulli {
    fn sample<R: RngCore>(&self, rng: &mut R) -> S {
        S::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: S) -> S {
        S::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &value.to_f64(),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Parameters are not accessible from the distribution struct
        DistributionInfo::new("Bernoulli", vec![])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Gamma {
    fn sample<R: RngCore>(&self, rng: &mut R) -> S {
        S::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: S) -> S {
        S::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &value.to_f64(),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Parameters are not accessible from the distribution struct
        DistributionInfo::new("Gamma", vec![])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::discrete::Categorical {
    fn sample<R: RngCore>(&self, rng: &mut R) -> S {
        S::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: S) -> S {
        S::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &value.to_f64(),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Parameters are not accessible from the distribution struct
        DistributionInfo::new("Categorical", vec![])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::SimpleScalar;
    use rand::SeedableRng;

    #[test]
    fn test_normal_distribution() {
        let dist = aleator_core::distributions::normal(0.0, 1.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        // Test sampling
        let sample: SimpleScalar = Distribution::sample(&dist, &mut rng);
        assert!(sample.is_finite());

        // Test log_prob
        let log_prob: SimpleScalar = Distribution::log_prob(&dist, SimpleScalar::from_f64(0.0));
        assert!(log_prob.is_finite());
        assert!(log_prob.to_f64() < 0.0); // Log prob should be negative

        // Test dist_info
        let info = <aleator_core::distributions::continuous::Normal as Distribution<SimpleScalar>>::dist_info(&dist);
        assert_eq!(info.type_name, "Normal");
        assert_eq!(info.parameters, Vec::<f64>::new());
    }

    #[test]
    fn test_beta_distribution() {
        let dist = aleator_core::distributions::beta(2.0, 3.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        // Test sampling
        let sample: SimpleScalar = Distribution::sample(&dist, &mut rng);
        assert!(sample.is_finite());
        assert!(sample.to_f64() >= 0.0 && sample.to_f64() <= 1.0);

        // Test log_prob
        let log_prob: SimpleScalar = Distribution::log_prob(&dist, SimpleScalar::from_f64(0.5));
        assert!(log_prob.is_finite());

        // Test dist_info
        let info = <aleator_core::distributions::continuous::Beta as Distribution<SimpleScalar>>::dist_info(&dist);
        assert_eq!(info.type_name, "Beta");
        assert_eq!(info.parameters, Vec::<f64>::new());
    }
}
