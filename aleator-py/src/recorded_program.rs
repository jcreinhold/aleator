//! Recorded program implementation for JIT compilation.
//!
//! This module implements Program<GradientContext> for recorded Python models,
//! enabling JIT compilation via the autodiff system.

use crate::recording::{ParamRef, RecordedOp, RecordedProgram};
use aleator::autodiff::GradientContext;
use aleator_core::distributions::{bernoulli, beta, gamma, normal, uniform};
use aleator_core::{Context, ContextError, Program};

impl Program<GradientContext> for RecordedProgram {
    type Output = f64;

    #[allow(clippy::indexing_slicing)] // All indices are bounds-checked by match guards
    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Track sampled values for use in observe operations
        let mut param_values = vec![0.0; self.num_params];

        for op in &self.operations {
            match op {
                RecordedOp::Sample {
                    name,
                    dist_type,
                    params,
                    param_idx,
                } => {
                    // Create and sample from the distribution
                    let value = match dist_type.as_str() {
                        "Normal" if params.len() >= 2 => ctx.sample(name.as_str(), &normal(params[0], params[1]))?,
                        "Beta" if params.len() >= 2 => ctx.sample(name.as_str(), &beta(params[0], params[1]))?,
                        "Gamma" if params.len() >= 2 => ctx.sample(name.as_str(), &gamma(params[0], params[1]))?,
                        "Uniform" if params.len() >= 2 => ctx.sample(name.as_str(), &uniform(params[0], params[1]))?,
                        "Bernoulli" if !params.is_empty() => ctx.sample(name.as_str(), &bernoulli(params[0]))?,
                        _ => {
                            return Err(ContextError::Custom(format!(
                                "Unsupported distribution type: {dist_type}"
                            )));
                        }
                    };

                    // Store the sampled value for potential use in observe
                    if *param_idx < param_values.len() {
                        param_values[*param_idx] = value;
                    }
                }

                RecordedOp::Observe {
                    name,
                    dist_type,
                    params,
                    value,
                } => {
                    // Resolve parameter references to actual values
                    let resolved_params: Vec<f64> = params
                        .iter()
                        .map(|p| match p {
                            ParamRef::Constant(v) => *v,
                            ParamRef::Parameter(idx) => {
                                if *idx < param_values.len() {
                                    param_values[*idx]
                                } else {
                                    0.0 // Fallback value
                                }
                            }
                        })
                        .collect();

                    // Create distribution with resolved parameters and observe
                    match dist_type.as_str() {
                        "Normal" if resolved_params.len() >= 2 => {
                            ctx.observe(name.as_str(), &normal(resolved_params[0], resolved_params[1]), *value)?;
                        }
                        "Beta" if resolved_params.len() >= 2 => {
                            ctx.observe(name.as_str(), &beta(resolved_params[0], resolved_params[1]), *value)?;
                        }
                        "Gamma" if resolved_params.len() >= 2 => {
                            ctx.observe(name.as_str(), &gamma(resolved_params[0], resolved_params[1]), *value)?;
                        }
                        "Uniform" if resolved_params.len() >= 2 => {
                            ctx.observe(name.as_str(), &uniform(resolved_params[0], resolved_params[1]), *value)?;
                        }
                        "Bernoulli" if !resolved_params.is_empty() => {
                            ctx.observe(name.as_str(), &bernoulli(resolved_params[0]), *value)?;
                        }
                        _ => {
                            return Err(ContextError::Custom(format!(
                                "Unsupported distribution type for observe: {dist_type}"
                            )));
                        }
                    }
                }
            }
        }

        // Return value doesn't affect inference
        Ok(0.0)
    }
}
