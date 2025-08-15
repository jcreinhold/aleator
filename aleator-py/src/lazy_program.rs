//! Fixed lazy program execution for Python models with symbolic values.
//!
//! This module implements the Rust side of the lazy distribution approach,
//! allowing Python models with dependent parameters to be executed efficiently
//! with aleator's autodiff system.

#![allow(clippy::arithmetic_side_effects)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::{bernoulli, beta, gamma, normal, uniform};
use aleator::autodiff::api::values::Value;
use aleator_core::{ContextError, Program};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Specification for a value (constant, parameter, or operation).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ValueSpec {
    /// Constant value
    #[serde(rename = "constant")]
    Constant { value: f64 },

    /// Parameter reference
    #[serde(rename = "param")]
    Param { index: usize },

    /// Binary operation
    #[serde(rename = "op")]
    Op {
        op: String,
        left: Box<ValueSpec>,
        right: Box<ValueSpec>,
    },
}

impl ValueSpec {
    /// Resolve to concrete value given parameter values (execution mode).
    fn resolve(&self, params: &HashMap<usize, f64>) -> Result<f64, String> {
        match self {
            Self::Constant { value } => Ok(*value),

            Self::Param { index } => params
                .get(index)
                .copied()
                .ok_or_else(|| format!("Missing parameter at index {index}")),

            Self::Op { op, left, right } => {
                let left_val = left.resolve(params)?;
                let right_val = right.resolve(params)?;

                match op.as_str() {
                    "add" => Ok(left_val + right_val),
                    "sub" => Ok(left_val - right_val),
                    "mul" => Ok(left_val * right_val),
                    "div" => {
                        if right_val.abs() < 1e-10 {
                            Err(format!("Division by near-zero value: {right_val}"))
                        } else {
                            Ok(left_val / right_val)
                        }
                    }
                    "pow" => Ok(left_val.powf(right_val)),
                    _ => Err(format!("Unknown operation: {op}")),
                }
            }
        }
    }

    /// Resolve to Value type given parameter Values (recording mode).
    fn resolve_as_value(
        &self,
        params: &HashMap<usize, Value>,
        builder: &mut Option<&mut aleator::autodiff::compiler::graphs::graph::GraphBuilder>,
    ) -> Result<Value, String> {
        match self {
            Self::Constant { value } => Ok(Value::immediate(*value)),

            Self::Param { index } => params
                .get(index)
                .cloned()
                .ok_or_else(|| format!("Missing parameter at index {index}")),

            Self::Op { op, left, right } => {
                // Use with_builder to make the builder available for nested operations
                if let Some(b) = builder {
                    aleator::autodiff::api::values::Value::with_builder(b, || {
                        let left_val = left.resolve_as_value(params, &mut None)?;
                        let right_val = right.resolve_as_value(params, &mut None)?;

                        match op.as_str() {
                            "add" => Ok(left_val + right_val),
                            "sub" => Ok(left_val - right_val),
                            "mul" => Ok(left_val * right_val),
                            "div" => Ok(left_val / right_val),
                            "pow" => Ok(left_val.powf(right_val, None)),
                            _ => Err(format!("Unknown operation: {op}")),
                        }
                    })
                } else {
                    // No builder available, operate in immediate mode
                    let left_val = left.resolve_as_value(params, builder)?;
                    let right_val = right.resolve_as_value(params, builder)?;

                    match op.as_str() {
                        "add" => Ok(left_val + right_val),
                        "sub" => Ok(left_val - right_val),
                        "mul" => Ok(left_val * right_val),
                        "div" => Ok(left_val / right_val),
                        "pow" => Ok(left_val.powf(right_val, None)),
                        _ => Err(format!("Unknown operation: {op}")),
                    }
                }
            }
        }
    }
}

/// Specification for a lazy distribution.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum DistSpec {
    Normal {
        mu: ValueSpec,
        sigma: ValueSpec,
    },
    Gamma {
        shape: ValueSpec,
        rate: ValueSpec,
    },
    Beta {
        alpha: ValueSpec,
        beta: ValueSpec,
    },
    Uniform {
        low: ValueSpec,
        high: ValueSpec,
    },
    Exponential {
        rate: ValueSpec,
    },
    Cauchy {
        location: ValueSpec,
        scale: ValueSpec,
    },
    HalfCauchy {
        scale: ValueSpec,
    },
    HalfNormal {
        sigma: ValueSpec,
    },
    StudentT {
        df: ValueSpec,
        loc: ValueSpec,
        scale: ValueSpec,
    },
    Bernoulli {
        p: ValueSpec,
    },
}

/// Operation in the lazy program.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Operation {
    /// Sample from a distribution
    Sample {
        name: String,
        distribution: DistSpec,
        param_idx: usize,
    },

    /// Observe data from a distribution
    Observe {
        name: String,
        distribution: DistSpec,
        value: f64,
    },
}

/// A lazy program that can be replayed with different parameters.
#[derive(Clone, Debug)]
pub struct LazyProgram {
    operations: Vec<Operation>,
    num_params: usize,
    /// Track which parameters need transforms (distribution type for each param)
    param_transforms: Vec<Option<String>>,
}

impl LazyProgram {
    /// Create a new lazy program from operations.
    pub fn new(operations: Vec<Operation>, num_params: usize) -> Self {
        // Determine transforms for each parameter
        let mut param_transforms = vec![None; num_params];

        for op in &operations {
            if let Operation::Sample {
                distribution,
                param_idx,
                ..
            } = op
            {
                if *param_idx < num_params {
                    // Record the distribution type for this parameter
                    if let Some(transform) = param_transforms.get_mut(*param_idx) {
                        *transform = Some(match distribution {
                            DistSpec::Beta { .. } => "Beta".to_string(),
                            DistSpec::Gamma { .. } => "Gamma".to_string(),
                            DistSpec::Exponential { .. } => "Exponential".to_string(),
                            DistSpec::HalfNormal { .. } => "HalfNormal".to_string(),
                            DistSpec::HalfCauchy { .. } => "HalfCauchy".to_string(),
                            _ => "Identity".to_string(),
                        });
                    }
                }
            }
        }

        Self {
            operations,
            num_params,
            param_transforms,
        }
    }

    /// Get the number of parameters.
    pub fn num_params(&self) -> usize {
        self.num_params
    }

    /// Get transform types for parameters.
    pub fn param_transforms(&self) -> &[Option<String>] {
        &self.param_transforms
    }
}

impl Program<GradientContext> for LazyProgram {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        // Check if we're in recording mode
        let is_recording = ctx.is_recording();

        // Track parameter values - as Value for recording mode, converted to f64 for execution
        let mut param_values_f64 = HashMap::new();
        let mut param_values_value = HashMap::new();

        for op in &self.operations {
            match op {
                Operation::Sample {
                    name,
                    distribution,
                    param_idx,
                } => {
                    // Sample from distribution based on mode
                    let value = if is_recording {
                        // Recording mode: use Value types throughout
                        match distribution {
                            DistSpec::Normal { mu, sigma } => {
                                // Get builder and wrap parameter resolution in with_builder
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (mu_val, sigma_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let mu = mu
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                                            let sigma = sigma
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;
                                            Ok::<_, ContextError>((mu, sigma))
                                        })?;
                                    ctx.sample(name, &normal(mu_val, sigma_val))?
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Gamma { shape, rate } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (shape_val, rate_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let shape = shape
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                                            let rate = rate
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;
                                            Ok::<_, ContextError>((shape, rate))
                                        })?;
                                    ctx.sample(name, &gamma(shape_val, rate_val))?
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Beta {
                                alpha,
                                beta: beta_param,
                            } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (alpha_val, beta_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let alpha = alpha
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                                            let beta = beta_param
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;
                                            Ok::<_, ContextError>((alpha, beta))
                                        })?;
                                    ctx.sample(name, &beta(alpha_val, beta_val))?
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Uniform { low, high } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (low_val, high_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let low = low
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                                            let high = high
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;
                                            Ok::<_, ContextError>((low, high))
                                        })?;
                                    ctx.sample(name, &uniform(low_val, high_val))?
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Bernoulli { p } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let p_val = aleator::autodiff::api::values::Value::with_builder(builder, || {
                                        p.resolve_as_value(&param_values_value, &mut None)
                                            .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))
                                    })?;
                                    ctx.sample(name, &bernoulli(p_val))?
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            _ => {
                                return Err(ContextError::Custom(
                                    "Distribution not yet implemented in recording mode".to_string(),
                                ));
                            }
                        }
                    } else {
                        // Execution mode: use f64 types with validation
                        match distribution {
                            DistSpec::Normal { mu, sigma } => {
                                let mu_val = mu
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                                let sigma_val = sigma
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;

                                if sigma_val <= 0.0 {
                                    return Err(ContextError::Custom(format!(
                                        "Normal sigma must be positive, got {sigma_val}"
                                    )));
                                }

                                ctx.sample(name, &normal(mu_val, sigma_val))?
                            }

                            DistSpec::Gamma { shape, rate } => {
                                let shape_val = shape
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                                let rate_val = rate
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;

                                if shape_val <= 0.0 || rate_val <= 0.0 {
                                    return Err(ContextError::Custom(format!(
                                        "Gamma parameters must be positive: shape={shape_val}, rate={rate_val}"
                                    )));
                                }

                                ctx.sample(name, &gamma(shape_val, rate_val))?
                            }

                            DistSpec::Beta {
                                alpha,
                                beta: beta_param,
                            } => {
                                let alpha_val = alpha
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                                let beta_val = beta_param
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;

                                if alpha_val <= 0.0 || beta_val <= 0.0 {
                                    return Err(ContextError::Custom(format!(
                                        "Beta parameters must be positive: alpha={alpha_val}, beta={beta_val}"
                                    )));
                                }

                                ctx.sample(name, &beta(alpha_val, beta_val))?
                            }

                            DistSpec::Uniform { low, high } => {
                                let low_val = low
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                                let high_val = high
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;

                                if low_val >= high_val {
                                    return Err(ContextError::Custom(format!(
                                        "Uniform requires low < high: low={low_val}, high={high_val}"
                                    )));
                                }

                                ctx.sample(name, &uniform(low_val, high_val))?
                            }

                            DistSpec::Bernoulli { p } => {
                                let p_val = p
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;

                                if !(0.0..=1.0).contains(&p_val) {
                                    return Err(ContextError::Custom(format!(
                                        "Bernoulli p must be in [0, 1], got {p_val}"
                                    )));
                                }

                                ctx.sample(name, &bernoulli(p_val))?
                            }

                            _ => {
                                return Err(ContextError::Custom(
                                    "Distribution not yet implemented in execution mode".to_string(),
                                ));
                            }
                        }
                    };

                    // Apply transform if needed before storing
                    // The value from ctx.sample is in unconstrained space when called from NUTS
                    // We need to transform it to constrained space for use in subsequent operations
                    let stored_value = if is_recording {
                        // In recording mode, apply transform using Value operations
                        if let Some(transform_type) = self.param_transforms.get(*param_idx).and_then(|t| t.as_ref()) {
                            // Apply forward transform (unconstrained -> constrained)
                            match transform_type.as_str() {
                                "Beta" => {
                                    // Beta uses logit transform: constrained = sigmoid(unconstrained)
                                    // sigmoid(x) = 1 / (1 + exp(-x))
                                    if let Some(builder) = ctx.graph_builder_mut() {
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let one = Value::immediate(1.0);
                                            let neg_value = Value::immediate(0.0) - value.clone();
                                            let exp_neg = neg_value.exp(None);
                                            let denom = one.clone() + exp_neg;
                                            Ok::<_, ContextError>(one / denom)
                                        })?
                                    } else {
                                        value // Fallback if no builder
                                    }
                                }
                                "Gamma" | "Exponential" | "HalfNormal" | "HalfCauchy" => {
                                    // These use log transform: constrained = exp(unconstrained)
                                    value.exp(None)
                                }
                                _ => value, // No transform needed
                            }
                        } else {
                            value // No transform needed
                        }
                    } else {
                        // In execution mode, apply transform using f64 operations
                        let unconstrained = value.as_f64();
                        let constrained = if let Some(transform_type) =
                            self.param_transforms.get(*param_idx).and_then(|t| t.as_ref())
                        {
                            match transform_type.as_str() {
                                "Beta" => {
                                    // sigmoid transform
                                    1.0 / (1.0 + (-unconstrained).exp())
                                }
                                "Gamma" | "Exponential" | "HalfNormal" | "HalfCauchy" => {
                                    // exp transform
                                    unconstrained.exp()
                                }
                                _ => unconstrained, // No transform
                            }
                        } else {
                            unconstrained
                        };
                        Value::immediate(constrained)
                    };

                    // Store the transformed value
                    if is_recording {
                        param_values_value.insert(*param_idx, stored_value);
                    } else {
                        param_values_f64.insert(*param_idx, stored_value.as_f64());
                    }
                }

                Operation::Observe {
                    name,
                    distribution,
                    value,
                } => {
                    // Handle observations similarly
                    if is_recording {
                        match distribution {
                            DistSpec::Normal { mu, sigma } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (mu_val, sigma_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let mu = mu
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                                            let sigma = sigma
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;
                                            Ok::<_, ContextError>((mu, sigma))
                                        })?;
                                    ctx.observe(name, &normal(mu_val, sigma_val), *value)?;
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Gamma { shape, rate } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (shape_val, rate_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let shape = shape
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                                            let rate = rate
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;
                                            Ok::<_, ContextError>((shape, rate))
                                        })?;
                                    ctx.observe(name, &gamma(shape_val, rate_val), *value)?;
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Beta {
                                alpha,
                                beta: beta_param,
                            } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (alpha_val, beta_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let alpha = alpha
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                                            let beta = beta_param
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;
                                            Ok::<_, ContextError>((alpha, beta))
                                        })?;
                                    ctx.observe(name, &beta(alpha_val, beta_val), *value)?;
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Uniform { low, high } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let (low_val, high_val) =
                                        aleator::autodiff::api::values::Value::with_builder(builder, || {
                                            let low = low
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                                            let high = high
                                                .resolve_as_value(&param_values_value, &mut None)
                                                .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;
                                            Ok::<_, ContextError>((low, high))
                                        })?;
                                    ctx.observe(name, &uniform(low_val, high_val), *value)?;
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            DistSpec::Bernoulli { p } => {
                                if let Some(builder) = ctx.graph_builder_mut() {
                                    let p_val = aleator::autodiff::api::values::Value::with_builder(builder, || {
                                        p.resolve_as_value(&param_values_value, &mut None)
                                            .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))
                                    })?;
                                    ctx.observe(name, &bernoulli(p_val), *value)?;
                                } else {
                                    return Err(ContextError::Custom("No graph builder available".to_string()));
                                }
                            }

                            _ => {
                                // Other distributions in observe
                                return Err(ContextError::Custom(
                                    "Distribution type not yet implemented for observe in recording mode".to_string(),
                                ));
                            }
                        }
                    } else {
                        // Execution mode observations
                        match distribution {
                            DistSpec::Normal { mu, sigma } => {
                                let mu_val = mu
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                                let sigma_val = sigma
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;

                                if sigma_val <= 0.0 {
                                    return Err(ContextError::Custom(format!(
                                        "Normal sigma must be positive, got {sigma_val}"
                                    )));
                                }

                                ctx.observe(name, &normal(mu_val, sigma_val), *value)?;
                            }

                            DistSpec::Gamma { shape, rate } => {
                                let shape_val = shape
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                                let rate_val = rate
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;

                                if shape_val <= 0.0 || rate_val <= 0.0 {
                                    return Err(ContextError::Custom(format!(
                                        "Gamma parameters must be positive: shape={shape_val}, rate={rate_val}"
                                    )));
                                }

                                ctx.observe(name, &gamma(shape_val, rate_val), *value)?;
                            }

                            DistSpec::Beta {
                                alpha,
                                beta: beta_param,
                            } => {
                                let alpha_val = alpha
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                                let beta_val = beta_param
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;

                                if alpha_val <= 0.0 || beta_val <= 0.0 {
                                    return Err(ContextError::Custom(format!(
                                        "Beta parameters must be positive: alpha={alpha_val}, beta={beta_val}"
                                    )));
                                }

                                ctx.observe(name, &beta(alpha_val, beta_val), *value)?;
                            }

                            DistSpec::Uniform { low, high } => {
                                let low_val = low
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                                let high_val = high
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;

                                if low_val >= high_val {
                                    return Err(ContextError::Custom(format!(
                                        "Uniform requires low < high: low={low_val}, high={high_val}"
                                    )));
                                }

                                ctx.observe(name, &uniform(low_val, high_val), *value)?;
                            }

                            DistSpec::Bernoulli { p } => {
                                let p_val = p
                                    .resolve(&param_values_f64)
                                    .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;

                                if !(0.0..=1.0).contains(&p_val) {
                                    return Err(ContextError::Custom(format!(
                                        "Bernoulli p must be in [0, 1], got {p_val}"
                                    )));
                                }

                                ctx.observe(name, &bernoulli(p_val), *value)?;
                            }

                            _ => {
                                // Other distributions in observe
                                return Err(ContextError::Custom(
                                    "Distribution type not yet implemented for observe in execution mode".to_string(),
                                ));
                            }
                        }
                    }
                }
            }
        }

        Ok(Value::immediate(0.0)) // Return value doesn't affect inference
    }
}

/// Python wrapper for lazy program.
#[pyclass(name = "LazyProgram")]
pub struct PyLazyProgram {
    program: LazyProgram,
}

#[pymethods]
impl PyLazyProgram {
    /// Create a lazy program from JSON specification.
    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        // Parse the JSON
        let spec: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| PyValueError::new_err(format!("Invalid JSON: {e}")))?;

        // Extract operations and num_params
        let operations = spec
            .get("operations")
            .and_then(|v| v.as_array())
            .ok_or_else(|| PyValueError::new_err("Missing 'operations' field"))?;

        let num_params =
            spec.get("num_params")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| PyValueError::new_err("Missing or invalid 'num_params' field"))? as usize;

        // Parse operations
        let mut parsed_ops = Vec::new();
        for op_json in operations {
            let op: Operation = serde_json::from_value(op_json.clone())
                .map_err(|e| PyValueError::new_err(format!("Invalid operation: {e}")))?;
            parsed_ops.push(op);
        }

        Ok(Self {
            program: LazyProgram::new(parsed_ops, num_params),
        })
    }

    /// Get the number of parameters in the program.
    #[getter]
    fn num_params(&self) -> usize {
        self.program.num_params()
    }

    /// Get the parameter transforms for debugging.
    #[getter]
    fn param_transforms(&self) -> Vec<Option<String>> {
        self.program.param_transforms().to_vec()
    }
}

impl PyLazyProgram {
    /// Get a clone of the internal program for use with autodiff.
    /// This is a Rust-only method, not exposed to Python.
    pub(crate) fn get_program(&self) -> LazyProgram {
        self.program.clone()
    }
}
