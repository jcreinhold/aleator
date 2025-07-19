#![allow(clippy::type_repetition_in_bounds)]
//! Distribution trait and implementations for context-based sampling.

use super::trace::DistributionInfo;
use aleator_core::backend::{ComputationBackend, TensorBackend};
use aleator_core::value::{Shape, Value};
use rand::RngCore;

/// Trait for distributions that can be used with the context system.
///
/// This trait bridges between aleator-core distributions and the context system,
/// providing additional metadata needed for trace recording.
pub trait Distribution<B: ComputationBackend> {
    /// Sample from the distribution using the provided RNG.
    fn sample<R: RngCore>(&self, rng: &mut R) -> B::Scalar;

    /// Compute the log probability of a value under this distribution.
    fn log_prob(&self, value: &B::Scalar) -> B::Scalar;

    /// Get distribution information for trace recording.
    fn dist_info(&self) -> DistributionInfo;
}

// Implementations for aleator-core distributions

impl<B: ComputationBackend> Distribution<B> for aleator_core::distributions::continuous::Normal {
    fn sample<R: RngCore>(&self, rng: &mut R) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &B::to_f64(value),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Normal distribution has mean and std parameters
        use aleator_core::backend::{ComputationBackend as CB, NativeBackend};
        let mean = NativeBackend::to_f64(self.mean());
        let std = self.std().to_f64();
        DistributionInfo::new("Normal", vec![mean, std])
    }
}

impl<B: ComputationBackend> Distribution<B> for aleator_core::distributions::continuous::Beta {
    fn sample<R: RngCore>(&self, rng: &mut R) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &B::to_f64(value),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Beta distribution has alpha and beta parameters
        let alpha = self.alpha().to_f64();
        let beta = self.beta().to_f64();
        DistributionInfo::new("Beta", vec![alpha, beta])
    }
}

impl<B: ComputationBackend> Distribution<B> for aleator_core::distributions::continuous::Uniform {
    fn sample<R: RngCore>(&self, rng: &mut R) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &B::to_f64(value),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Uniform distribution has min and max parameters
        use aleator_core::backend::{ComputationBackend as CB, NativeBackend};
        let min = NativeBackend::to_f64(self.min());
        let max = NativeBackend::to_f64(self.max());
        DistributionInfo::new("Uniform", vec![min, max])
    }
}

impl<B: ComputationBackend> Distribution<B> for aleator_core::distributions::discrete::Bernoulli {
    fn sample<R: RngCore>(&self, rng: &mut R) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &B::to_f64(value),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Bernoulli distribution has p parameter
        let p = self.p().to_f64();
        DistributionInfo::new("Bernoulli", vec![p])
    }
}

impl<B: ComputationBackend> Distribution<B> for aleator_core::distributions::continuous::Gamma {
    fn sample<R: RngCore>(&self, rng: &mut R) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &B::to_f64(value),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Gamma distribution has shape and rate parameters
        let shape = self.shape().to_f64();
        let rate = self.rate().to_f64();
        DistributionInfo::new("Gamma", vec![shape, rate])
    }
}

impl<B: ComputationBackend> Distribution<B> for aleator_core::distributions::discrete::Categorical {
    fn sample<R: RngCore>(&self, rng: &mut R) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::sample(self, rng))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        B::from_f64(aleator_core::distributions::Distribution::log_prob(
            self,
            &B::to_f64(value),
        ))
    }

    fn dist_info(&self) -> DistributionInfo {
        // Categorical distribution has probabilities vector
        let probs: Vec<f64> = self
            .probabilities()
            .iter()
            .map(aleator_core::types::Probability::to_f64)
            .collect();
        DistributionInfo::new("Categorical", probs)
    }
}

/// Bridge trait for shape-aware distributions to work with the context system.
///
/// This trait allows tensor-valued distributions to be used with Context
/// while maintaining backward compatibility with scalar distributions.
pub trait ValueDistribution<B: ComputationBackend> {
    /// Sample a value from the distribution.
    fn sample_value<R: RngCore>(&self, rng: &mut R) -> Value<B>;

    /// Sample a batch of values with the given shape.
    fn sample_batch<R: RngCore>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B>;

    /// Compute the log probability of a value.
    fn log_prob_value(&self, value: &Value<B>) -> Value<B>;

    /// Get distribution information for trace recording.
    fn dist_info(&self) -> DistributionInfo;
}

// Implement ValueDistribution for shape-aware distributions
impl<B: TensorBackend + Clone> ValueDistribution<B> for aleator_core::distributions::shape_aware::Normal<B> {
    fn sample_value<R: RngCore>(&self, rng: &mut R) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample(self, rng)
    }

    fn sample_batch<R: RngCore>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample_batch(self, rng, batch_shape)
    }

    fn log_prob_value(&self, value: &Value<B>) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::log_prob(self, value)
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Normal", vec![])
    }
}

impl<B: TensorBackend + Clone> ValueDistribution<B> for aleator_core::distributions::shape_aware::Uniform<B> {
    fn sample_value<R: RngCore>(&self, rng: &mut R) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample(self, rng)
    }

    fn sample_batch<R: RngCore>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample_batch(self, rng, batch_shape)
    }

    fn log_prob_value(&self, value: &Value<B>) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::log_prob(self, value)
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Uniform", vec![])
    }
}

impl<B: TensorBackend + Clone> ValueDistribution<B> for aleator_core::distributions::shape_aware::Gamma<B> {
    fn sample_value<R: RngCore>(&self, rng: &mut R) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample(self, rng)
    }

    fn sample_batch<R: RngCore>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample_batch(self, rng, batch_shape)
    }

    fn log_prob_value(&self, value: &Value<B>) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::log_prob(self, value)
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Gamma", vec![])
    }
}

impl<B: TensorBackend + Clone> ValueDistribution<B> for aleator_core::distributions::shape_aware::Bernoulli<B> {
    fn sample_value<R: RngCore>(&self, rng: &mut R) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample(self, rng)
    }

    fn sample_batch<R: RngCore>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::sample_batch(self, rng, batch_shape)
    }

    fn log_prob_value(&self, value: &Value<B>) -> Value<B> {
        use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
        ShapeAwareDistribution::log_prob(self, value)
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Bernoulli", vec![])
    }
}

// Wrapper to make scalar distributions work with ValueDistribution
pub struct ScalarDistributionWrapper<B: ComputationBackend, D: Distribution<B>> {
    dist: D,
    _phantom: std::marker::PhantomData<B>,
}

impl<B: TensorBackend + Clone, D: Distribution<B>> ValueDistribution<B> for ScalarDistributionWrapper<B, D> {
    fn sample_value<R: RngCore>(&self, rng: &mut R) -> Value<B> {
        Value::scalar(self.dist.sample(rng))
    }

    fn sample_batch<R: RngCore>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        let numel = batch_shape.numel();
        let data: Vec<B::Scalar> = (0..numel).map(|_| self.dist.sample(rng)).collect();
        Value::tensor(B::tensor_from_slice(&data, batch_shape.dims()), batch_shape.clone())
    }

    fn log_prob_value(&self, value: &Value<B>) -> Value<B> {
        match value {
            Value::Scalar(s) => Value::scalar(self.dist.log_prob(s)),
            Value::Tensor { data, shape } => {
                let scalars = B::tensor_to_scalars(data);
                let log_probs: Vec<B::Scalar> = scalars.iter().map(|s| self.dist.log_prob(s)).collect();
                Value::tensor(B::tensor_from_slice(&log_probs, shape.dims()), shape.clone())
            }
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        self.dist.dist_info()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::{ComputationBackend, NativeBackend};
    use rand::SeedableRng;

    #[test]
    fn test_normal_distribution() {
        let dist = aleator_core::distributions::normal(0.0, 1.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        // Test sampling
        let sample = Distribution::<NativeBackend>::sample(&dist, &mut rng);
        assert!(<NativeBackend as ComputationBackend>::to_f64(&sample).is_finite());

        // Test log_prob
        let log_prob =
            Distribution::<NativeBackend>::log_prob(&dist, &<NativeBackend as ComputationBackend>::from_f64(0.0));
        assert!(<NativeBackend as ComputationBackend>::to_f64(&log_prob).is_finite());
        assert!(<NativeBackend as ComputationBackend>::to_f64(&log_prob) < 0.0); // Log prob should be negative

        // Test dist_info
        let info = <aleator_core::distributions::continuous::Normal as Distribution<NativeBackend>>::dist_info(&dist);
        assert_eq!(info.type_name, "Normal");
        assert_eq!(info.parameters, vec![0.0, 1.0]); // mean=0.0, std=1.0
    }

    #[test]
    fn test_beta_distribution() {
        let dist = aleator_core::distributions::beta(2.0, 3.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        // Test sampling
        let sample = Distribution::<NativeBackend>::sample(&dist, &mut rng);
        let sample_f64 = <NativeBackend as ComputationBackend>::to_f64(&sample);
        assert!(sample_f64.is_finite());
        assert!((0.0..=1.0).contains(&sample_f64));

        // Test log_prob
        let log_prob =
            Distribution::<NativeBackend>::log_prob(&dist, &<NativeBackend as ComputationBackend>::from_f64(0.5));
        assert!(<NativeBackend as ComputationBackend>::to_f64(&log_prob).is_finite());

        // Test dist_info
        let info = <aleator_core::distributions::continuous::Beta as Distribution<NativeBackend>>::dist_info(&dist);
        assert_eq!(info.type_name, "Beta");
        assert_eq!(info.parameters, vec![2.0, 3.0]); // alpha=2.0, beta=3.0
    }
}
