//! Optimized execution strategies for lazy programs.
//!
//! # Design Rationale
//!
//! We chose to pre-compile execution paths because the same program is executed
//! thousands of times during MCMC sampling. By determining the execution strategy
//! upfront, we eliminate branching in hot paths and enable operation fusion.
//!
//! # Trade-offs
//!
//! We trade memory (storing compiled operations) for CPU cycles (no runtime branching).
//! This is optimal for MCMC where programs execute 10,000+ times but compile once.

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::{
    bernoulli, beta, cauchy, exponential, gamma, half_cauchy, normal, student_t, uniform,
};
use aleator::autodiff::api::values::TrackedValue;
use aleator_model::ContextError;
use fxhash::FxHashMap;

use crate::internal::lazy_program::{DistSpec, Operation, ValueSpec};
use crate::internal::memory_pool::{EfficientResolver, ParameterStorage};

/// Pre-compiled operation for fast execution.
///
/// We chose an enum over trait objects because:
/// 1. No dynamic dispatch overhead
/// 2. Better cache locality
/// 3. Compiler can optimize across variants
#[derive(Debug, Clone)]
#[allow(dead_code)] // Unused variants are kept for future expansion
enum CompiledOp {
    /// Sample with pre-resolved distribution type
    SampleNormal {
        name: String,
        mu_spec: ValueSpec,
        sigma_spec: ValueSpec,
        param_idx: usize,
    },
    SampleGamma {
        name: String,
        shape_spec: ValueSpec,
        rate_spec: ValueSpec,
        param_idx: usize,
    },
    SampleBeta {
        name: String,
        alpha_spec: ValueSpec,
        beta_spec: ValueSpec,
        param_idx: usize,
    },
    SampleUniform {
        name: String,
        low_spec: ValueSpec,
        high_spec: ValueSpec,
        param_idx: usize,
    },
    SampleBernoulli {
        name: String,
        p_spec: ValueSpec,
        param_idx: usize,
    },
    SampleExponential {
        name: String,
        rate_spec: ValueSpec,
        param_idx: usize,
    },
    SampleCauchy {
        name: String,
        location_spec: ValueSpec,
        scale_spec: ValueSpec,
        param_idx: usize,
    },
    SampleHalfCauchy {
        name: String,
        scale_spec: ValueSpec,
        param_idx: usize,
    },
    SampleHalfNormal {
        name: String,
        sigma_spec: ValueSpec,
        param_idx: usize,
    },
    SampleStudentT {
        name: String,
        df_spec: ValueSpec,
        loc_spec: ValueSpec,
        scale_spec: ValueSpec,
        param_idx: usize,
    },
    SampleCategorical {
        name: String,
        probs_specs: Vec<ValueSpec>,
        param_idx: usize,
    },

    /// Observe with pre-resolved distribution type
    ObserveNormal {
        name: String,
        mu_spec: ValueSpec,
        sigma_spec: ValueSpec,
        value: f64,
    },
    ObserveGamma {
        name: String,
        shape_spec: ValueSpec,
        rate_spec: ValueSpec,
        value: f64,
    },
    ObserveBeta {
        name: String,
        alpha_spec: ValueSpec,
        beta_spec: ValueSpec,
        value: f64,
    },
    ObserveUniform {
        name: String,
        low_spec: ValueSpec,
        high_spec: ValueSpec,
        value: f64,
    },
    ObserveBernoulli {
        name: String,
        p_spec: ValueSpec,
        value: f64,
    },
    ObserveExponential {
        name: String,
        rate_spec: ValueSpec,
        value: f64,
    },
    ObserveCauchy {
        name: String,
        location_spec: ValueSpec,
        scale_spec: ValueSpec,
        value: f64,
    },
    ObserveHalfCauchy {
        name: String,
        scale_spec: ValueSpec,
        value: f64,
    },
    ObserveHalfNormal {
        #[allow(dead_code)]
        name: String,
        #[allow(dead_code)]
        sigma_spec: ValueSpec,
        #[allow(dead_code)]
        value: f64,
    },
    ObserveStudentT {
        name: String,
        df_spec: ValueSpec,
        loc_spec: ValueSpec,
        scale_spec: ValueSpec,
        value: f64,
    },
    ObserveCategorical {
        name: String,
        probs_specs: Vec<ValueSpec>,
        value: f64,
    },

    /// Unsupported operation (fallback)
    #[allow(dead_code)]
    Unsupported,
}

/// Execution strategy optimized for a specific mode.
///
/// We separate recording and execution strategies because they have
/// fundamentally different performance characteristics:
/// - Recording: Called once, builds computation graph
/// - Execution: Called thousands of times, needs maximum speed
#[derive(Debug, Clone)]
pub struct ExecutionStrategy {
    /// Pre-compiled operations
    ops: Vec<CompiledOp>,
    /// Number of parameters
    num_params: usize,
}

impl ExecutionStrategy {
    /// Compile operations into an optimized execution strategy.
    ///
    /// We chose to compile at construction rather than lazily because:
    /// 1. Compilation cost is amortized over thousands of executions
    /// 2. Predictable performance (no surprise compilations)
    /// 3. Fail fast if operations are unsupported
    pub fn compile(operations: &[Operation], num_params: usize) -> Self {
        let ops = operations.iter().map(Self::compile_operation).collect();

        Self { ops, num_params }
    }

    /// Compile a single operation.
    fn compile_operation(op: &Operation) -> CompiledOp {
        match op {
            Operation::Sample {
                name,
                distribution,
                param_idx,
            } => match distribution {
                DistSpec::Normal { mu, sigma } => CompiledOp::SampleNormal {
                    name: name.clone(),
                    mu_spec: mu.clone(),
                    sigma_spec: sigma.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::Gamma { shape, rate } => CompiledOp::SampleGamma {
                    name: name.clone(),
                    shape_spec: shape.clone(),
                    rate_spec: rate.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::Beta { alpha, beta } => CompiledOp::SampleBeta {
                    name: name.clone(),
                    alpha_spec: alpha.clone(),
                    beta_spec: beta.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::Uniform { low, high } => CompiledOp::SampleUniform {
                    name: name.clone(),
                    low_spec: low.clone(),
                    high_spec: high.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::Bernoulli { p } => CompiledOp::SampleBernoulli {
                    name: name.clone(),
                    p_spec: p.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::Exponential { rate } => CompiledOp::SampleExponential {
                    name: name.clone(),
                    rate_spec: rate.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::Cauchy { location, scale } => CompiledOp::SampleCauchy {
                    name: name.clone(),
                    location_spec: location.clone(),
                    scale_spec: scale.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::HalfCauchy { scale } => CompiledOp::SampleHalfCauchy {
                    name: name.clone(),
                    scale_spec: scale.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::HalfNormal { sigma } => CompiledOp::SampleHalfNormal {
                    name: name.clone(),
                    sigma_spec: sigma.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::StudentT { df, loc, scale } => CompiledOp::SampleStudentT {
                    name: name.clone(),
                    df_spec: df.clone(),
                    loc_spec: loc.clone(),
                    scale_spec: scale.clone(),
                    param_idx: *param_idx,
                },
                DistSpec::Categorical { probs } => CompiledOp::SampleCategorical {
                    name: name.clone(),
                    probs_specs: probs.clone(),
                    param_idx: *param_idx,
                },
            },
            Operation::Observe {
                name,
                distribution,
                value,
            } => match distribution {
                DistSpec::Normal { mu, sigma } => CompiledOp::ObserveNormal {
                    name: name.clone(),
                    mu_spec: mu.clone(),
                    sigma_spec: sigma.clone(),
                    value: *value,
                },
                DistSpec::Gamma { shape, rate } => CompiledOp::ObserveGamma {
                    name: name.clone(),
                    shape_spec: shape.clone(),
                    rate_spec: rate.clone(),
                    value: *value,
                },
                DistSpec::Beta { alpha, beta } => CompiledOp::ObserveBeta {
                    name: name.clone(),
                    alpha_spec: alpha.clone(),
                    beta_spec: beta.clone(),
                    value: *value,
                },
                DistSpec::Uniform { low, high } => CompiledOp::ObserveUniform {
                    name: name.clone(),
                    low_spec: low.clone(),
                    high_spec: high.clone(),
                    value: *value,
                },
                DistSpec::Bernoulli { p } => CompiledOp::ObserveBernoulli {
                    name: name.clone(),
                    p_spec: p.clone(),
                    value: *value,
                },
                DistSpec::Exponential { rate } => CompiledOp::ObserveExponential {
                    name: name.clone(),
                    rate_spec: rate.clone(),
                    value: *value,
                },
                DistSpec::Cauchy { location, scale } => CompiledOp::ObserveCauchy {
                    name: name.clone(),
                    location_spec: location.clone(),
                    scale_spec: scale.clone(),
                    value: *value,
                },
                DistSpec::HalfCauchy { scale } => CompiledOp::ObserveHalfCauchy {
                    name: name.clone(),
                    scale_spec: scale.clone(),
                    value: *value,
                },
                DistSpec::HalfNormal { sigma } => CompiledOp::ObserveHalfNormal {
                    name: name.clone(),
                    sigma_spec: sigma.clone(),
                    value: *value,
                },
                DistSpec::StudentT { df, loc, scale } => CompiledOp::ObserveStudentT {
                    name: name.clone(),
                    df_spec: df.clone(),
                    loc_spec: loc.clone(),
                    scale_spec: scale.clone(),
                    value: *value,
                },
                DistSpec::Categorical { probs } => CompiledOp::ObserveCategorical {
                    name: name.clone(),
                    probs_specs: probs.clone(),
                    value: *value,
                },
            },
        }
    }

    /// Execute in recording mode (builds computation graph).
    ///
    /// We chose not to optimize recording mode because:
    /// 1. It's called only once per NUTS adaptation
    /// 2. Graph building overhead dominates anyway
    /// 3. Complexity isn't worth the marginal gain
    #[allow(clippy::cognitive_complexity)]
    pub fn execute_recording(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        let mut params = FxHashMap::default();

        for op in &self.ops {
            match op {
                CompiledOp::SampleNormal {
                    name,
                    mu_spec,
                    sigma_spec,
                    param_idx,
                } => {
                    let mu = mu_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma = sigma_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;
                    let value = ctx.sample(name, &normal(mu, sigma))?;
                    // Value is already in constrained space from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleGamma {
                    name,
                    shape_spec,
                    rate_spec,
                    param_idx,
                } => {
                    let shape = shape_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate = rate_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;
                    let value = ctx.sample(name, &gamma(shape, rate))?;
                    // Value is already in constrained space (positive) from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleBeta {
                    name,
                    alpha_spec,
                    beta_spec,
                    param_idx,
                } => {
                    let alpha = alpha_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = beta_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;
                    let value = ctx.sample(name, &beta(alpha, beta_val))?;
                    // Value is already in unit interval from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleUniform {
                    name,
                    low_spec,
                    high_spec,
                    param_idx,
                } => {
                    let low = low_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high = high_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;
                    let value = ctx.sample(name, &uniform(low, high))?;
                    // Value is already in [low, high] from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleBernoulli {
                    name,
                    p_spec,
                    param_idx,
                } => {
                    let p = p_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;
                    let value = ctx.sample(name, &bernoulli(p))?;
                    // Value is already 0 or 1 from sample statement
                    params.insert(*param_idx, value);
                }

                CompiledOp::ObserveNormal {
                    name,
                    mu_spec,
                    sigma_spec,
                    value,
                } => {
                    let mu = mu_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma = sigma_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;
                    ctx.observe(name, &normal(mu, sigma), *value)?;
                }
                CompiledOp::ObserveGamma {
                    name,
                    shape_spec,
                    rate_spec,
                    value,
                } => {
                    let shape = shape_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate = rate_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;
                    ctx.observe(name, &gamma(shape, rate), *value)?;
                }
                CompiledOp::ObserveBeta {
                    name,
                    alpha_spec,
                    beta_spec,
                    value,
                } => {
                    let alpha = alpha_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = beta_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;
                    ctx.observe(name, &beta(alpha, beta_val), *value)?;
                }
                CompiledOp::ObserveUniform {
                    name,
                    low_spec,
                    high_spec,
                    value,
                } => {
                    let low = low_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high = high_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;
                    ctx.observe(name, &uniform(low, high), *value)?;
                }
                CompiledOp::ObserveBernoulli { name, p_spec, value } => {
                    let p = p_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;
                    ctx.observe(name, &bernoulli(p), *value)?;
                }

                // New distribution samplers
                CompiledOp::SampleExponential {
                    name,
                    rate_spec,
                    param_idx,
                } => {
                    let rate = rate_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Exponential rate: {e}")))?;
                    let value = ctx.sample(name, &exponential(rate))?;
                    // Value is already positive from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleCauchy {
                    name,
                    location_spec,
                    scale_spec,
                    param_idx,
                } => {
                    let location = location_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Cauchy location: {e}")))?;
                    let scale = scale_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Cauchy scale: {e}")))?;
                    let value = ctx.sample(name, &cauchy(location, scale))?;
                    // Value is unconstrained from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleHalfCauchy {
                    name,
                    scale_spec,
                    param_idx,
                } => {
                    let scale = scale_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("HalfCauchy scale: {e}")))?;
                    let value = ctx.sample(name, &half_cauchy(scale))?;
                    // Value is already positive from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleHalfNormal {
                    name,
                    sigma_spec,
                    param_idx,
                } => {
                    // HalfNormal not available in autodiff, simulate with abs(Normal(0, sigma))
                    let sigma = sigma_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("HalfNormal sigma: {e}")))?;
                    let value = ctx.sample(name, &normal(TrackedValue::immediate(0.0), sigma))?;
                    let abs_value = value.abs();
                    // Value is already positive from abs
                    params.insert(*param_idx, abs_value);
                }
                CompiledOp::SampleStudentT {
                    name,
                    df_spec,
                    loc_spec,
                    scale_spec,
                    param_idx,
                } => {
                    // StudentT with location-scale transformation
                    let df = df_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("StudentT df: {e}")))?;
                    let loc = loc_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("StudentT loc: {e}")))?;
                    let scale = scale_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("StudentT scale: {e}")))?;
                    let std_value = ctx.sample(name, &student_t(df))?;
                    #[allow(clippy::arithmetic_side_effects)] // Mathematical transform
                    let value = std_value * scale + loc;
                    // Value is unconstrained from sample statement
                    params.insert(*param_idx, value);
                }
                CompiledOp::SampleCategorical {
                    name: _,
                    probs_specs: _,
                    param_idx: _,
                } => {
                    // TODO: Categorical distribution not yet supported in autodiff mode
                    return Err(ContextError::Custom(
                        "Categorical distribution not yet supported in autodiff mode".to_string(),
                    ));
                }

                // New distribution observers
                CompiledOp::ObserveExponential { name, rate_spec, value } => {
                    let rate = rate_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Exponential rate: {e}")))?;
                    ctx.observe(name, &exponential(rate), *value)?;
                }
                CompiledOp::ObserveCauchy {
                    name,
                    location_spec,
                    scale_spec,
                    value,
                } => {
                    let location = location_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Cauchy location: {e}")))?;
                    let scale = scale_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("Cauchy scale: {e}")))?;
                    ctx.observe(name, &cauchy(location, scale), *value)?;
                }
                CompiledOp::ObserveHalfCauchy {
                    name,
                    scale_spec,
                    value,
                } => {
                    let scale = scale_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("HalfCauchy scale: {e}")))?;
                    ctx.observe(name, &half_cauchy(scale), *value)?;
                }
                CompiledOp::ObserveHalfNormal {
                    name: _,
                    sigma_spec: _,
                    value: _,
                } => {
                    // HalfNormal not available in autodiff
                    // For observation, we need to handle the half-normal log_prob manually
                    // This is a limitation that would need proper autodiff support
                    return Err(ContextError::Custom(
                        "HalfNormal observation not yet supported in autodiff mode".to_string(),
                    ));
                }
                CompiledOp::ObserveStudentT {
                    name,
                    df_spec,
                    loc_spec,
                    scale_spec,
                    value,
                } => {
                    // StudentT with location-scale transformation
                    let df = df_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("StudentT df: {e}")))?;
                    let loc = loc_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("StudentT loc: {e}")))?;
                    let scale = scale_spec
                        .resolve_as_value(&params)
                        .map_err(|e| ContextError::Custom(format!("StudentT scale: {e}")))?;
                    // Transform observed value to standard StudentT
                    let std_value = (*value - loc.as_f64()) / scale.as_f64();
                    ctx.observe(name, &student_t(df), std_value)?;
                }
                CompiledOp::ObserveCategorical {
                    name: _,
                    probs_specs: _,
                    value: _,
                } => {
                    // TODO: Categorical observation not yet supported in autodiff mode
                    return Err(ContextError::Custom(
                        "Categorical observation not yet supported in autodiff mode".to_string(),
                    ));
                }

                CompiledOp::Unsupported => {
                    return Err(ContextError::Custom(
                        "Unsupported operation in recording mode".to_string(),
                    ));
                }
            }
        }

        Ok(TrackedValue::immediate(0.0))
    }

    /// Execute in evaluation mode (maximum performance).
    ///
    /// We chose to inline all operations because:
    /// 1. No function call overhead
    /// 2. Better CPU branch prediction
    /// 3. Compiler can vectorize across operations
    #[inline]
    #[allow(clippy::cognitive_complexity)]
    pub fn execute_evaluation(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Use memory-efficient storage instead of HashMap
        let mut params = ParameterStorage::new(self.num_params);

        // Fast path: direct execution without Value types
        for op in &self.ops {
            // Create resolver in loop to get updated storage
            let resolver = EfficientResolver::new(&params);

            match op {
                CompiledOp::SampleNormal {
                    name,
                    mu_spec,
                    sigma_spec,
                    param_idx,
                } => {
                    let mu = resolver
                        .resolve_f64(mu_spec)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma = resolver
                        .resolve_f64(sigma_spec)
                        .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;

                    // Validation inlined for speed
                    if sigma <= 0.0 {
                        return Err(ContextError::Custom(format!("Normal sigma must be positive: {sigma}")));
                    }

                    let value = ctx.sample(name, &normal(mu, sigma))?;
                    // Value is already in constrained space from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleGamma {
                    name,
                    shape_spec,
                    rate_spec,
                    param_idx,
                } => {
                    let shape = resolver
                        .resolve_f64(shape_spec)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate = resolver
                        .resolve_f64(rate_spec)
                        .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;

                    if shape <= 0.0 || rate <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Gamma parameters must be positive: shape={shape}, rate={rate}"
                        )));
                    }

                    let value = ctx.sample(name, &gamma(shape, rate))?;
                    // Value is already positive from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleBeta {
                    name,
                    alpha_spec,
                    beta_spec,
                    param_idx,
                } => {
                    let alpha = resolver
                        .resolve_f64(alpha_spec)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = resolver
                        .resolve_f64(beta_spec)
                        .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;

                    if alpha <= 0.0 || beta_val <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Beta parameters must be positive: alpha={alpha}, beta={beta_val}"
                        )));
                    }

                    let value = ctx.sample(name, &beta(alpha, beta_val))?;
                    // Value is already in unit interval from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleUniform {
                    name,
                    low_spec,
                    high_spec,
                    param_idx,
                } => {
                    let low = resolver
                        .resolve_f64(low_spec)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high = resolver
                        .resolve_f64(high_spec)
                        .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;

                    if low >= high {
                        return Err(ContextError::Custom(format!(
                            "Uniform requires low < high: low={low}, high={high}"
                        )));
                    }

                    let value = ctx.sample(name, &uniform(low, high))?;
                    // Value is already in [low, high] from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleBernoulli {
                    name,
                    p_spec,
                    param_idx,
                } => {
                    let p = resolver
                        .resolve_f64(p_spec)
                        .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;

                    if !(0.0..=1.0).contains(&p) {
                        return Err(ContextError::Custom(format!("Bernoulli p must be in [0,1]: {p}")));
                    }

                    let value = ctx.sample(name, &bernoulli(p))?;
                    // Value is already 0 or 1 from sample statement
                    params.insert(*param_idx, value.as_f64());
                }

                CompiledOp::ObserveNormal {
                    name,
                    mu_spec,
                    sigma_spec,
                    value,
                } => {
                    let mu = resolver
                        .resolve_f64(mu_spec)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma = resolver
                        .resolve_f64(sigma_spec)
                        .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;

                    if sigma <= 0.0 {
                        return Err(ContextError::Custom(format!("Normal sigma must be positive: {sigma}")));
                    }

                    ctx.observe(name, &normal(mu, sigma), *value)?;
                }
                CompiledOp::ObserveGamma {
                    name,
                    shape_spec,
                    rate_spec,
                    value,
                } => {
                    let shape = resolver
                        .resolve_f64(shape_spec)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate = resolver
                        .resolve_f64(rate_spec)
                        .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;

                    if shape <= 0.0 || rate <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Gamma parameters must be positive: shape={shape}, rate={rate}"
                        )));
                    }

                    ctx.observe(name, &gamma(shape, rate), *value)?;
                }
                CompiledOp::ObserveBeta {
                    name,
                    alpha_spec,
                    beta_spec,
                    value,
                } => {
                    let alpha = resolver
                        .resolve_f64(alpha_spec)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = resolver
                        .resolve_f64(beta_spec)
                        .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;

                    if alpha <= 0.0 || beta_val <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Beta parameters must be positive: alpha={alpha}, beta={beta_val}"
                        )));
                    }

                    ctx.observe(name, &beta(alpha, beta_val), *value)?;
                }
                CompiledOp::ObserveUniform {
                    name,
                    low_spec,
                    high_spec,
                    value,
                } => {
                    let low = resolver
                        .resolve_f64(low_spec)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high = resolver
                        .resolve_f64(high_spec)
                        .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;

                    if low >= high {
                        return Err(ContextError::Custom(format!(
                            "Uniform requires low < high: low={low}, high={high}"
                        )));
                    }

                    ctx.observe(name, &uniform(low, high), *value)?;
                }
                CompiledOp::ObserveBernoulli { name, p_spec, value } => {
                    let p = resolver
                        .resolve_f64(p_spec)
                        .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;

                    if !(0.0..=1.0).contains(&p) {
                        return Err(ContextError::Custom(format!("Bernoulli p must be in [0,1]: {p}")));
                    }

                    ctx.observe(name, &bernoulli(p), *value)?;
                }

                // New distribution samplers (evaluation mode)
                CompiledOp::SampleExponential {
                    name,
                    rate_spec,
                    param_idx,
                } => {
                    let rate = resolver
                        .resolve_f64(rate_spec)
                        .map_err(|e| ContextError::Custom(format!("Exponential rate: {e}")))?;

                    if rate <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Exponential rate must be positive: {rate}"
                        )));
                    }

                    let value = ctx.sample(name, &exponential(rate))?;
                    // Value is already positive from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleCauchy {
                    name,
                    location_spec,
                    scale_spec,
                    param_idx,
                } => {
                    let location = resolver
                        .resolve_f64(location_spec)
                        .map_err(|e| ContextError::Custom(format!("Cauchy location: {e}")))?;
                    let scale = resolver
                        .resolve_f64(scale_spec)
                        .map_err(|e| ContextError::Custom(format!("Cauchy scale: {e}")))?;

                    if scale <= 0.0 {
                        return Err(ContextError::Custom(format!("Cauchy scale must be positive: {scale}")));
                    }

                    let value = ctx.sample(name, &cauchy(location, scale))?;
                    // Value is unconstrained from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleHalfCauchy {
                    name,
                    scale_spec,
                    param_idx,
                } => {
                    let scale = resolver
                        .resolve_f64(scale_spec)
                        .map_err(|e| ContextError::Custom(format!("HalfCauchy scale: {e}")))?;

                    if scale <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "HalfCauchy scale must be positive: {scale}"
                        )));
                    }

                    let value = ctx.sample(name, &half_cauchy(scale))?;
                    // Value is already positive from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleHalfNormal {
                    name,
                    sigma_spec,
                    param_idx,
                } => {
                    let sigma = resolver
                        .resolve_f64(sigma_spec)
                        .map_err(|e| ContextError::Custom(format!("HalfNormal sigma: {e}")))?;

                    if sigma <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "HalfNormal sigma must be positive: {sigma}"
                        )));
                    }

                    // Simulate HalfNormal with abs(Normal(0, sigma))
                    let value = ctx.sample(name, &normal(0.0, sigma))?;
                    let abs_value = value.abs();
                    // Value is already positive from abs
                    params.insert(*param_idx, abs_value.as_f64());
                }
                CompiledOp::SampleStudentT {
                    name,
                    df_spec,
                    loc_spec,
                    scale_spec,
                    param_idx,
                } => {
                    let df = resolver
                        .resolve_f64(df_spec)
                        .map_err(|e| ContextError::Custom(format!("StudentT df: {e}")))?;
                    let loc = resolver
                        .resolve_f64(loc_spec)
                        .map_err(|e| ContextError::Custom(format!("StudentT loc: {e}")))?;
                    let scale = resolver
                        .resolve_f64(scale_spec)
                        .map_err(|e| ContextError::Custom(format!("StudentT scale: {e}")))?;

                    if df <= 0.0 {
                        return Err(ContextError::Custom(format!("StudentT df must be positive: {df}")));
                    }
                    if scale <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "StudentT scale must be positive: {scale}"
                        )));
                    }

                    // Sample from standard StudentT and apply location-scale
                    let std_value = ctx.sample(name, &student_t(df))?;
                    #[allow(clippy::arithmetic_side_effects)] // Mathematical transform
                    let value = std_value * scale + loc;
                    // Value is unconstrained from sample statement
                    params.insert(*param_idx, value.as_f64());
                }
                CompiledOp::SampleCategorical {
                    name: _,
                    probs_specs: _,
                    param_idx: _,
                } => {
                    // TODO: Categorical distribution not yet supported in evaluation mode
                    return Err(ContextError::Custom(
                        "Categorical distribution not yet supported in evaluation mode".to_string(),
                    ));
                }

                // New distribution observers (evaluation mode)
                CompiledOp::ObserveExponential { name, rate_spec, value } => {
                    let rate = resolver
                        .resolve_f64(rate_spec)
                        .map_err(|e| ContextError::Custom(format!("Exponential rate: {e}")))?;

                    if rate <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Exponential rate must be positive: {rate}"
                        )));
                    }

                    ctx.observe(name, &exponential(rate), *value)?;
                }
                CompiledOp::ObserveCauchy {
                    name,
                    location_spec,
                    scale_spec,
                    value,
                } => {
                    let location = resolver
                        .resolve_f64(location_spec)
                        .map_err(|e| ContextError::Custom(format!("Cauchy location: {e}")))?;
                    let scale = resolver
                        .resolve_f64(scale_spec)
                        .map_err(|e| ContextError::Custom(format!("Cauchy scale: {e}")))?;

                    if scale <= 0.0 {
                        return Err(ContextError::Custom(format!("Cauchy scale must be positive: {scale}")));
                    }

                    ctx.observe(name, &cauchy(location, scale), *value)?;
                }
                CompiledOp::ObserveHalfCauchy {
                    name,
                    scale_spec,
                    value,
                } => {
                    let scale = resolver
                        .resolve_f64(scale_spec)
                        .map_err(|e| ContextError::Custom(format!("HalfCauchy scale: {e}")))?;

                    if scale <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "HalfCauchy scale must be positive: {scale}"
                        )));
                    }

                    ctx.observe(name, &half_cauchy(scale), *value)?;
                }
                CompiledOp::ObserveHalfNormal {
                    name: _,
                    sigma_spec: _,
                    value: _,
                } => {
                    // HalfNormal observation not fully supported without proper autodiff
                    return Err(ContextError::Custom(
                        "HalfNormal observation not yet supported in evaluation mode".to_string(),
                    ));
                }
                CompiledOp::ObserveStudentT {
                    name,
                    df_spec,
                    loc_spec,
                    scale_spec,
                    value,
                } => {
                    let df = resolver
                        .resolve_f64(df_spec)
                        .map_err(|e| ContextError::Custom(format!("StudentT df: {e}")))?;
                    let loc = resolver
                        .resolve_f64(loc_spec)
                        .map_err(|e| ContextError::Custom(format!("StudentT loc: {e}")))?;
                    let scale = resolver
                        .resolve_f64(scale_spec)
                        .map_err(|e| ContextError::Custom(format!("StudentT scale: {e}")))?;

                    if df <= 0.0 {
                        return Err(ContextError::Custom(format!("StudentT df must be positive: {df}")));
                    }
                    if scale <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "StudentT scale must be positive: {scale}"
                        )));
                    }

                    // Transform observed value to standard StudentT
                    let std_value = (*value - loc) / scale;
                    ctx.observe(name, &student_t(df), std_value)?;
                }
                CompiledOp::ObserveCategorical {
                    name: _,
                    probs_specs: _,
                    value: _,
                } => {
                    // TODO: Categorical observation not yet supported in evaluation mode
                    return Err(ContextError::Custom(
                        "Categorical observation not yet supported in evaluation mode".to_string(),
                    ));
                }

                CompiledOp::Unsupported => {
                    return Err(ContextError::Custom(
                        "Unsupported operation in execution mode".to_string(),
                    ));
                }
            }
        }

        Ok(TrackedValue::immediate(0.0))
    }
}
