//! Shape-aware discrete probability distributions.

use super::ShapeAwareDistribution;
use crate::backend::{ComputationBackend, TensorBackend};
use crate::distributions::DistributionError;
use crate::shape::Shape;
use crate::value::Value;
use rand::Rng;

/// Shape-aware Bernoulli distribution.
#[derive(Debug, Clone)]
pub struct Bernoulli<B: ComputationBackend> {
    prob: Value<B>,
}

impl<B: ComputationBackend + TensorBackend> Bernoulli<B> {
    /// Create a new Bernoulli distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if any probability is not in [0, 1].
    pub fn new(prob: Value<B>) -> Result<Self, DistributionError> {
        // Validate 0 <= prob <= 1
        match &prob {
            Value::Scalar(p) => {
                let p_f64 = B::to_f64(p);
                if !(0.0..=1.0).contains(&p_f64) {
                    return Err(DistributionError::InvalidParameter(
                        "Probability must be in [0, 1]".to_string(),
                    ));
                }
            }
            Value::Tensor { data, .. } => {
                let values = B::tensor_to_scalars(data);
                for val in values {
                    let p_f64 = B::to_f64(&val);
                    if !(0.0..=1.0).contains(&p_f64) {
                        return Err(DistributionError::InvalidParameter(
                            "All probabilities must be in [0, 1]".to_string(),
                        ));
                    }
                }
            }
        }

        Ok(Self { prob })
    }
}

impl<B: ComputationBackend + TensorBackend> ShapeAwareDistribution<B> for Bernoulli<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> Value<B> {
        match &self.prob {
            Value::Scalar(p) => {
                let u: f64 = rng.random();
                Value::Scalar(B::from_f64(if u < B::to_f64(p) { 1.0 } else { 0.0 }))
            }
            Value::Tensor { data, shape } => {
                let probs = B::tensor_to_scalars(data);
                let mut samples = Vec::with_capacity(probs.len());

                for p in probs {
                    let u: f64 = rng.random();
                    samples.push(B::from_f64(if u < B::to_f64(&p) { 1.0 } else { 0.0 }));
                }

                let tensor = B::tensor_from_slice(&samples, shape.dims());
                Value::Tensor {
                    data: tensor,
                    shape: shape.clone(),
                }
            }
        }
    }

    fn sample_batch<R: Rng>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        let batch_numel = batch_shape.numel();
        let event_shape = self.prob.shape();
        let event_numel = event_shape.numel();
        let total_numel = batch_numel * event_numel;

        let mut result_shape_dims = batch_shape.dims().to_vec();
        result_shape_dims.extend_from_slice(event_shape.dims());
        let result_shape = Shape::new(result_shape_dims);

        let mut samples = Vec::with_capacity(total_numel);

        for _ in 0..batch_numel {
            let sample = self.sample(rng);
            match sample {
                Value::Scalar(s) => samples.push(s),
                Value::Tensor { data, .. } => {
                    samples.extend(B::tensor_to_scalars(&data));
                }
            }
        }

        let tensor = B::tensor_from_slice(&samples, result_shape.dims());
        Value::Tensor {
            data: tensor,
            shape: result_shape,
        }
    }

    fn log_prob(&self, value: &Value<B>) -> Value<B> {
        // Bernoulli: P(x=1) = p, P(x=0) = 1-p
        // log P(x) = x*log(p) + (1-x)*log(1-p)

        let shape = self
            .prob
            .shape()
            .broadcast_shape(&value.shape())
            .expect("Shapes should be broadcastable");

        let prob_broadcast = self.prob.broadcast_to(&shape);
        let value_broadcast = value.broadcast_to(&shape);

        match (shape.is_scalar(), &prob_broadcast, &value_broadcast) {
            (true, Value::Scalar(p), Value::Scalar(v)) => {
                let v_f64 = B::to_f64(v);
                let _p_f64 = B::to_f64(p);

                let log_p = if (v_f64 - 1.0).abs() < 1e-10 {
                    // x = 1
                    B::log(p)
                } else if v_f64.abs() < 1e-10 {
                    // x = 0
                    B::log(&B::sub(&B::from_f64(1.0), p))
                } else {
                    B::from_f64(f64::NEG_INFINITY)
                };

                Value::Scalar(log_p)
            }
            _ => {
                let numel = shape.numel();
                let mut log_probs = Vec::with_capacity(numel);

                let prob_values = match &prob_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                let value_values = match &value_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                for (p, val) in prob_values.iter().zip(value_values.iter()) {
                    let v_f64 = B::to_f64(val);

                    let log_p = if (v_f64 - 1.0).abs() < 1e-10 {
                        B::log(p)
                    } else if v_f64.abs() < 1e-10 {
                        B::log(&B::sub(&B::from_f64(1.0), p))
                    } else {
                        B::from_f64(f64::NEG_INFINITY)
                    };

                    log_probs.push(log_p);
                }

                let tensor = B::tensor_from_slice(&log_probs, shape.dims());
                Value::Tensor { data: tensor, shape }
            }
        }
    }
}
