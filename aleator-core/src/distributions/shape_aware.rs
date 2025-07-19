//! Shape-aware probability distributions.
//!
//! This module provides distributions that work with both scalars and tensors,
//! supporting automatic broadcasting and batch sampling.

#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::use_self)]
#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use crate::backend::{ComputationBackend, TensorBackend};
use crate::distributions::DistributionError;
use crate::shape::Shape;
use crate::value::Value;
use rand::Rng;
use rand_distr::{Gamma as RandGamma, Normal as RandNormal};
use std::f64::consts::PI;

/// Trait for shape-aware probability distributions.
///
/// This trait extends the distribution concept to work with both scalar
/// and tensor values, supporting automatic broadcasting.
pub trait ShapeAwareDistribution<B: ComputationBackend>: Send + Sync {
    /// Sample a value from this distribution.
    ///
    /// The output shape is determined by the parameter shapes through broadcasting.
    fn sample<R: Rng>(&self, rng: &mut R) -> Value<B>;

    /// Sample multiple values in a batch.
    ///
    /// The output shape is the concatenation of `batch_shape` and the distribution's event shape.
    fn sample_batch<R: Rng>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B>;

    /// Compute the log probability density/mass at the given value.
    ///
    /// The output shape is determined by broadcasting the input value with the parameters.
    fn log_prob(&self, value: &Value<B>) -> Value<B>;
}

/// Shape-aware Normal (Gaussian) distribution.
#[derive(Debug, Clone)]
pub struct Normal<B: ComputationBackend> {
    mean: Value<B>,
    std: Value<B>,
    /// The shape resulting from broadcasting mean and std
    shape: Shape,
}

impl<B: ComputationBackend + TensorBackend> Normal<B> {
    /// Create a new normal distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The standard deviation contains non-positive values
    /// - The shapes of mean and std cannot be broadcast together
    pub fn new(mean: Value<B>, std: Value<B>) -> Result<Self, DistributionError> {
        // Validate std > 0
        match &std {
            Value::Scalar(s) => {
                if B::to_f64(s) <= 0.0 {
                    return Err(DistributionError::InvalidParameter(
                        "Standard deviation must be positive".to_string(),
                    ));
                }
            }
            Value::Tensor { data, .. } => {
                let values = B::tensor_to_scalars(data);
                for val in values {
                    if B::to_f64(&val) <= 0.0 {
                        return Err(DistributionError::InvalidParameter(
                            "All standard deviation values must be positive".to_string(),
                        ));
                    }
                }
            }
        }

        // Check if shapes can be broadcast
        let shape = mean.shape().broadcast_shape(&std.shape()).map_err(|_| {
            DistributionError::InvalidParameter("Mean and std shapes cannot be broadcast together".to_string())
        })?;

        Ok(Self { mean, std, shape })
    }
}

impl<B: ComputationBackend + TensorBackend> ShapeAwareDistribution<B> for Normal<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> Value<B> {
        match (&self.mean, &self.std) {
            // Scalar mean, scalar std
            (Value::Scalar(mean), Value::Scalar(std)) => {
                let dist = RandNormal::<f64>::new(B::to_f64(mean), B::to_f64(std)).expect("Valid normal parameters");
                Value::Scalar(B::from_f64(rng.sample(dist)))
            }
            // Need tensor sampling
            _ => {
                // Sample for each element
                let numel = self.shape.numel();
                let mut samples = Vec::with_capacity(numel);

                // Broadcast parameters to common shape
                let mean_broadcast = self.mean.broadcast_to(&self.shape);
                let std_broadcast = self.std.broadcast_to(&self.shape);

                // Extract values
                let mean_values = match &mean_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); numel],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                let std_values = match &std_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); numel],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                // Sample each element
                for (mean, std) in mean_values.iter().zip(std_values.iter()) {
                    let dist = RandNormal::<f64>::new(*mean, *std).expect("Valid normal parameters");
                    samples.push(B::from_f64(rng.sample(dist)));
                }

                // Create tensor
                let tensor = B::tensor_from_slice(&samples, self.shape.dims());
                Value::Tensor {
                    data: tensor,
                    shape: self.shape.clone(),
                }
            }
        }
    }

    fn sample_batch<R: Rng>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        let batch_numel = batch_shape.numel();
        let event_numel = self.shape.numel();
        let total_numel = batch_numel * event_numel;

        // Combine batch shape with event shape
        let mut result_shape_dims = batch_shape.dims().to_vec();
        result_shape_dims.extend_from_slice(self.shape.dims());
        let result_shape = Shape::new(result_shape_dims);

        // Sample all elements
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
        // Broadcast all to common shape
        let shape = self
            .mean
            .shape()
            .broadcast_shape(&self.std.shape())
            .and_then(|s| s.broadcast_shape(&value.shape()))
            .expect("Shapes should be broadcastable");

        let mean_broadcast = self.mean.broadcast_to(&shape);
        let std_broadcast = self.std.broadcast_to(&shape);
        let value_broadcast = value.broadcast_to(&shape);

        // Compute log prob element-wise
        match (shape.is_scalar(), &mean_broadcast, &std_broadcast, &value_broadcast) {
            // All scalar
            (true, Value::Scalar(mean), Value::Scalar(std), Value::Scalar(v)) => {
                // z = (x - μ) / σ
                let z = B::div(&B::sub(v, mean), std);

                // log(pdf) = -0.5 * z² - log(σ) - 0.5 * log(2π)
                let neg_half = B::from_f64(-0.5);
                let half = B::from_f64(0.5);
                let z_squared = B::mul(&z, &z);
                let log_2pi = B::from_f64((2.0 * PI).ln());

                Value::Scalar(B::sub(
                    &B::sub(&B::mul(&neg_half, &z_squared), &B::log(std)),
                    &B::mul(&half, &log_2pi),
                ))
            }
            // Need tensor computation
            _ => {
                let numel = shape.numel();
                let mut log_probs = Vec::with_capacity(numel);

                // Extract values
                let mean_values = match &mean_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                let std_values = match &std_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                let value_values = match &value_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                // Compute log prob for each element
                let neg_half = B::from_f64(-0.5);
                let half = B::from_f64(0.5);
                let log_2pi = B::from_f64((2.0 * PI).ln());

                for ((mean, std), val) in mean_values.iter().zip(std_values.iter()).zip(value_values.iter()) {
                    let z = B::div(&B::sub(val, mean), std);
                    let z_squared = B::mul(&z, &z);

                    let log_p = B::sub(
                        &B::sub(&B::mul(&neg_half, &z_squared), &B::log(std)),
                        &B::mul(&half, &log_2pi),
                    );
                    log_probs.push(log_p);
                }

                let tensor = B::tensor_from_slice(&log_probs, shape.dims());
                Value::Tensor { data: tensor, shape }
            }
        }
    }
}

/// Shape-aware Uniform distribution.
#[derive(Debug, Clone)]
pub struct Uniform<B: ComputationBackend> {
    low: Value<B>,
    high: Value<B>,
    shape: Shape,
}

impl<B: ComputationBackend + TensorBackend> Uniform<B> {
    /// Create a new uniform distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - low >= high for any element
    /// - The shapes cannot be broadcast together
    pub fn new(low: Value<B>, high: Value<B>) -> Result<Self, DistributionError> {
        // Validate low < high
        match (&low, &high) {
            (Value::Scalar(l), Value::Scalar(h)) => {
                if B::to_f64(l) >= B::to_f64(h) {
                    return Err(DistributionError::InvalidParameter(
                        "Low must be less than high".to_string(),
                    ));
                }
            }
            _ => {
                // Check element-wise after broadcasting
                let shape = low.shape().broadcast_shape(&high.shape()).map_err(|_| {
                    DistributionError::InvalidParameter("Low and high shapes cannot be broadcast together".to_string())
                })?;

                let low_broadcast = low.broadcast_to(&shape);
                let high_broadcast = high.broadcast_to(&shape);

                let low_values = match &low_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); shape.numel()],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                let high_values = match &high_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); shape.numel()],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                for (l, h) in low_values.iter().zip(high_values.iter()) {
                    if l >= h {
                        return Err(DistributionError::InvalidParameter(
                            "All low values must be less than corresponding high values".to_string(),
                        ));
                    }
                }
            }
        }

        let shape = low.shape().broadcast_shape(&high.shape()).map_err(|_| {
            DistributionError::InvalidParameter("Low and high shapes cannot be broadcast together".to_string())
        })?;

        Ok(Self { low, high, shape })
    }
}

impl<B: ComputationBackend + TensorBackend> ShapeAwareDistribution<B> for Uniform<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> Value<B> {
        match (&self.low, &self.high) {
            // Scalar bounds
            (Value::Scalar(low), Value::Scalar(high)) => {
                let u: f64 = rng.random();
                let low_f64 = B::to_f64(low);
                let high_f64 = B::to_f64(high);
                Value::Scalar(B::from_f64(u.mul_add(high_f64 - low_f64, low_f64)))
            }
            // Need tensor sampling
            _ => {
                let numel = self.shape.numel();
                let mut samples = Vec::with_capacity(numel);

                // Broadcast parameters
                let low_broadcast = self.low.broadcast_to(&self.shape);
                let high_broadcast = self.high.broadcast_to(&self.shape);

                // Extract values
                let low_values = match &low_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); numel],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                let high_values = match &high_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); numel],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                // Sample each element
                for (low, high) in low_values.iter().zip(high_values.iter()) {
                    let u: f64 = rng.random();
                    samples.push(B::from_f64(low + u * (high - low)));
                }

                let tensor = B::tensor_from_slice(&samples, self.shape.dims());
                Value::Tensor {
                    data: tensor,
                    shape: self.shape.clone(),
                }
            }
        }
    }

    fn sample_batch<R: Rng>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        let batch_numel = batch_shape.numel();
        let event_numel = self.shape.numel();
        let total_numel = batch_numel * event_numel;

        let mut result_shape_dims = batch_shape.dims().to_vec();
        result_shape_dims.extend_from_slice(self.shape.dims());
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
        // Broadcast all to common shape
        let shape = self
            .low
            .shape()
            .broadcast_shape(&self.high.shape())
            .and_then(|s| s.broadcast_shape(&value.shape()))
            .expect("Shapes should be broadcastable");

        let low_broadcast = self.low.broadcast_to(&shape);
        let high_broadcast = self.high.broadcast_to(&shape);
        let value_broadcast = value.broadcast_to(&shape);

        // For uniform: log(1/(high-low)) if low <= x < high, else -inf
        match (shape.is_scalar(), &low_broadcast, &high_broadcast, &value_broadcast) {
            (true, Value::Scalar(low), Value::Scalar(high), Value::Scalar(v)) => {
                let v_f64 = B::to_f64(v);
                let low_f64 = B::to_f64(low);
                let high_f64 = B::to_f64(high);

                if v_f64 >= low_f64 && v_f64 < high_f64 {
                    Value::Scalar(B::neg(&B::log(&B::sub(high, low))))
                } else {
                    Value::Scalar(B::from_f64(f64::NEG_INFINITY))
                }
            }
            _ => {
                let numel = shape.numel();
                let mut log_probs = Vec::with_capacity(numel);

                // Extract values
                let low_values = match &low_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                let high_values = match &high_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                let value_values = match &value_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                for ((low, high), val) in low_values.iter().zip(high_values.iter()).zip(value_values.iter()) {
                    let v_f64 = B::to_f64(val);
                    let low_f64 = B::to_f64(low);
                    let high_f64 = B::to_f64(high);

                    let log_p = if v_f64 >= low_f64 && v_f64 < high_f64 {
                        B::neg(&B::log(&B::sub(high, low)))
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

/// Shape-aware Gamma distribution.
#[derive(Debug, Clone)]
pub struct Gamma<B: ComputationBackend> {
    alpha: Value<B>,
    beta: Value<B>,
    shape: Shape,
}

impl<B: ComputationBackend + TensorBackend> Gamma<B> {
    /// Create a new gamma distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - alpha <= 0 or beta <= 0 for any element
    /// - The shapes cannot be broadcast together
    pub fn new(alpha: Value<B>, beta: Value<B>) -> Result<Self, DistributionError> {
        // Validate alpha > 0 and beta > 0
        for (param, name) in [(&alpha, "alpha"), (&beta, "beta")] {
            match param {
                Value::Scalar(s) => {
                    if B::to_f64(s) <= 0.0 {
                        return Err(DistributionError::InvalidParameter(format!("{name} must be positive")));
                    }
                }
                Value::Tensor { data, .. } => {
                    let values = B::tensor_to_scalars(data);
                    for val in values {
                        if B::to_f64(&val) <= 0.0 {
                            return Err(DistributionError::InvalidParameter(format!(
                                "All {name} values must be positive"
                            )));
                        }
                    }
                }
            }
        }

        let shape = alpha.shape().broadcast_shape(&beta.shape()).map_err(|_| {
            DistributionError::InvalidParameter("Alpha and beta shapes cannot be broadcast together".to_string())
        })?;

        Ok(Self { alpha, beta, shape })
    }
}

impl<B: ComputationBackend + TensorBackend> ShapeAwareDistribution<B> for Gamma<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> Value<B> {
        match (&self.alpha, &self.beta) {
            (Value::Scalar(alpha), Value::Scalar(beta)) => {
                let dist = RandGamma::<f64>::new(B::to_f64(alpha), B::to_f64(beta)).expect("Valid gamma parameters");
                Value::Scalar(B::from_f64(rng.sample(dist)))
            }
            _ => {
                let numel = self.shape.numel();
                let mut samples = Vec::with_capacity(numel);

                let alpha_broadcast = self.alpha.broadcast_to(&self.shape);
                let beta_broadcast = self.beta.broadcast_to(&self.shape);

                let alpha_values = match &alpha_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); numel],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                let beta_values = match &beta_broadcast {
                    Value::Scalar(s) => vec![B::to_f64(s); numel],
                    Value::Tensor { data, .. } => {
                        B::tensor_to_scalars(data).into_iter().map(|s| B::to_f64(&s)).collect()
                    }
                };

                for (alpha, beta) in alpha_values.iter().zip(beta_values.iter()) {
                    let dist = RandGamma::<f64>::new(*alpha, *beta).expect("Valid gamma parameters");
                    samples.push(B::from_f64(rng.sample(dist)));
                }

                let tensor = B::tensor_from_slice(&samples, self.shape.dims());
                Value::Tensor {
                    data: tensor,
                    shape: self.shape.clone(),
                }
            }
        }
    }

    fn sample_batch<R: Rng>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B> {
        let batch_numel = batch_shape.numel();
        let event_numel = self.shape.numel();
        let total_numel = batch_numel * event_numel;

        let mut result_shape_dims = batch_shape.dims().to_vec();
        result_shape_dims.extend_from_slice(self.shape.dims());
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
        // Γ(α, β): f(x) = β^α / Γ(α) * x^(α-1) * exp(-β*x)
        // log f(x) = α*log(β) - logΓ(α) + (α-1)*log(x) - β*x

        let shape = self
            .alpha
            .shape()
            .broadcast_shape(&self.beta.shape())
            .and_then(|s| s.broadcast_shape(&value.shape()))
            .expect("Shapes should be broadcastable");

        let alpha_broadcast = self.alpha.broadcast_to(&shape);
        let beta_broadcast = self.beta.broadcast_to(&shape);
        let value_broadcast = value.broadcast_to(&shape);

        match (shape.is_scalar(), &alpha_broadcast, &beta_broadcast, &value_broadcast) {
            (true, Value::Scalar(alpha), Value::Scalar(beta), Value::Scalar(v)) => {
                if B::to_f64(v) <= 0.0 {
                    Value::Scalar(B::from_f64(f64::NEG_INFINITY))
                } else {
                    let alpha_f64 = B::to_f64(alpha);
                    let log_gamma_alpha = B::from_f64(libm::lgamma(alpha_f64));

                    let term1 = B::mul(alpha, &B::log(beta));
                    let term2 = B::mul(&B::sub(alpha, &B::from_f64(1.0)), &B::log(v));
                    let term3 = B::mul(beta, v);

                    Value::Scalar(B::sub(&B::add(&B::sub(&term1, &log_gamma_alpha), &term2), &term3))
                }
            }
            _ => {
                let numel = shape.numel();
                let mut log_probs = Vec::with_capacity(numel);

                let alpha_values = match &alpha_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                let beta_values = match &beta_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                let value_values = match &value_broadcast {
                    Value::Scalar(s) => vec![s.clone(); numel],
                    Value::Tensor { data, .. } => B::tensor_to_scalars(data),
                };

                for ((alpha, beta), val) in alpha_values.iter().zip(beta_values.iter()).zip(value_values.iter()) {
                    let log_p = if B::to_f64(val) <= 0.0 {
                        B::from_f64(f64::NEG_INFINITY)
                    } else {
                        let alpha_f64 = B::to_f64(alpha);
                        let log_gamma_alpha = B::from_f64(libm::lgamma(alpha_f64));

                        let term1 = B::mul(alpha, &B::log(beta));
                        let term2 = B::mul(&B::sub(alpha, &B::from_f64(1.0)), &B::log(val));
                        let term3 = B::mul(beta, val);

                        B::sub(&B::add(&B::sub(&term1, &log_gamma_alpha), &term2), &term3)
                    };
                    log_probs.push(log_p);
                }

                let tensor = B::tensor_from_slice(&log_probs, shape.dims());
                Value::Tensor { data: tensor, shape }
            }
        }
    }
}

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
