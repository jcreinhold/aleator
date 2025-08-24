//! Unified distribution handler to eliminate code duplication.
//!
//! This module provides a trait-based approach to handle all distributions
//! uniformly, reducing ~400 lines of duplicated code to a clean abstraction.

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::{bernoulli, beta, gamma, normal, uniform};
use aleator::autodiff::api::values::TrackedValue;
use aleator_core::ContextError;
use fxhash::FxHashMap;

use crate::lazy_program::DistSpec;
use crate::transform_system::TransformManager;

/// Unified operation handler to eliminate duplication.
#[allow(dead_code)] // Will be used when we integrate with full lazy execution
pub struct OperationHandler;

impl OperationHandler {
    /// Handle a sample operation uniformly with type-safe transforms.
    #[allow(dead_code)] // Will be used when we integrate with full lazy execution
    pub fn handle_sample_with_manager(
        ctx: &mut GradientContext,
        name: &str,
        distribution: &DistSpec,
        param_idx: usize,
        param_values_value: &mut FxHashMap<usize, TrackedValue>,
        param_values_f64: &mut FxHashMap<usize, f64>,
        transform_manager: &TransformManager,
    ) -> Result<(), ContextError> {
        let is_recording = ctx.is_recording();

        // Sample using the actual distribution types directly
        let value = if is_recording {
            match distribution {
                DistSpec::Normal { mu, sigma } => {
                    let mu_val = mu
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma_val = sigma
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;
                    ctx.sample(name, &normal(mu_val, sigma_val))?
                }
                DistSpec::Gamma { shape, rate } => {
                    let shape_val = shape
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate_val = rate
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;
                    ctx.sample(name, &gamma(shape_val, rate_val))?
                }
                DistSpec::Beta {
                    alpha,
                    beta: beta_param,
                } => {
                    let alpha_val = alpha
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = beta_param
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;
                    ctx.sample(name, &beta(alpha_val, beta_val))?
                }
                DistSpec::Uniform { low, high } => {
                    let low_val = low
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high_val = high
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;
                    ctx.sample(name, &uniform(low_val, high_val))?
                }
                DistSpec::Bernoulli { p } => {
                    let p_val = p
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;
                    ctx.sample(name, &bernoulli(p_val))?
                }
                _ => {
                    return Err(ContextError::Custom(
                        "Distribution not yet implemented in recording mode".to_string(),
                    ));
                }
            }
        } else {
            match distribution {
                DistSpec::Normal { mu, sigma } => {
                    let mu_val = mu
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma_val = sigma
                        .resolve(param_values_f64)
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
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate_val = rate
                        .resolve(param_values_f64)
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
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = beta_param
                        .resolve(param_values_f64)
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
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high_val = high
                        .resolve(param_values_f64)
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
                        .resolve(param_values_f64)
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

        // Apply transform and store
        let stored_value = transform_manager.apply_forward(value, param_idx, is_recording);

        if is_recording {
            param_values_value.insert(param_idx, stored_value);
        } else {
            param_values_f64.insert(param_idx, stored_value.as_f64());
        }

        Ok(())
    }

    /// Handle an observe operation uniformly.
    #[allow(dead_code)] // Will be used when we integrate with full lazy execution
    pub fn handle_observe(
        ctx: &mut GradientContext,
        name: &str,
        distribution: &DistSpec,
        value: f64,
        param_values_value: &FxHashMap<usize, TrackedValue>,
        param_values_f64: &FxHashMap<usize, f64>,
    ) -> Result<(), ContextError> {
        let is_recording = ctx.is_recording();

        if is_recording {
            if !ctx.has_graph_builder() {
                return Err(ContextError::Custom("No graph builder available".to_string()));
            }
            match distribution {
                DistSpec::Normal { mu, sigma } => {
                    let mu_val = mu
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma_val = sigma
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;
                    ctx.observe(name, &normal(mu_val, sigma_val), value)?;
                }
                DistSpec::Gamma { shape, rate } => {
                    let shape_val = shape
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate_val = rate
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;
                    ctx.observe(name, &gamma(shape_val, rate_val), value)?;
                }
                DistSpec::Beta {
                    alpha,
                    beta: beta_param,
                } => {
                    let alpha_val = alpha
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = beta_param
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;
                    ctx.observe(name, &beta(alpha_val, beta_val), value)?;
                }
                DistSpec::Uniform { low, high } => {
                    let low_val = low
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high_val = high
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;
                    ctx.observe(name, &uniform(low_val, high_val), value)?;
                }
                DistSpec::Bernoulli { p } => {
                    let p_val = p
                        .resolve_as_value(param_values_value)
                        .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;
                    ctx.observe(name, &bernoulli(p_val), value)?;
                }
                _ => {
                    return Err(ContextError::Custom(
                        "Distribution type not yet implemented for observe in recording mode".to_string(),
                    ));
                }
            }
        } else {
            match distribution {
                DistSpec::Normal { mu, sigma } => {
                    let mu_val = mu
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Normal mu: {e}")))?;
                    let sigma_val = sigma
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Normal sigma: {e}")))?;
                    if sigma_val <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Normal sigma must be positive, got {sigma_val}"
                        )));
                    }
                    ctx.observe(name, &normal(mu_val, sigma_val), value)?;
                }
                DistSpec::Gamma { shape, rate } => {
                    let shape_val = shape
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Gamma shape: {e}")))?;
                    let rate_val = rate
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Gamma rate: {e}")))?;
                    if shape_val <= 0.0 || rate_val <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Gamma parameters must be positive: shape={shape_val}, rate={rate_val}"
                        )));
                    }
                    ctx.observe(name, &gamma(shape_val, rate_val), value)?;
                }
                DistSpec::Beta {
                    alpha,
                    beta: beta_param,
                } => {
                    let alpha_val = alpha
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Beta alpha: {e}")))?;
                    let beta_val = beta_param
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Beta beta: {e}")))?;
                    if alpha_val <= 0.0 || beta_val <= 0.0 {
                        return Err(ContextError::Custom(format!(
                            "Beta parameters must be positive: alpha={alpha_val}, beta={beta_val}"
                        )));
                    }
                    ctx.observe(name, &beta(alpha_val, beta_val), value)?;
                }
                DistSpec::Uniform { low, high } => {
                    let low_val = low
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Uniform low: {e}")))?;
                    let high_val = high
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Uniform high: {e}")))?;
                    if low_val >= high_val {
                        return Err(ContextError::Custom(format!(
                            "Uniform requires low < high: low={low_val}, high={high_val}"
                        )));
                    }
                    ctx.observe(name, &uniform(low_val, high_val), value)?;
                }
                DistSpec::Bernoulli { p } => {
                    let p_val = p
                        .resolve(param_values_f64)
                        .map_err(|e| ContextError::Custom(format!("Bernoulli p: {e}")))?;
                    if !(0.0..=1.0).contains(&p_val) {
                        return Err(ContextError::Custom(format!(
                            "Bernoulli p must be in [0, 1], got {p_val}"
                        )));
                    }
                    ctx.observe(name, &bernoulli(p_val), value)?;
                }
                _ => {
                    return Err(ContextError::Custom(
                        "Distribution type not yet implemented for observe in execution mode".to_string(),
                    ));
                }
            }
        }

        Ok(())
    }

    /// Backwards-compatible `handle_sample` method.
    #[allow(dead_code)] // Will be used when we integrate with full lazy execution
    pub fn handle_sample(
        ctx: &mut GradientContext,
        name: &str,
        distribution: &DistSpec,
        param_idx: usize,
        param_values_value: &mut FxHashMap<usize, TrackedValue>,
        param_values_f64: &mut FxHashMap<usize, f64>,
        param_transforms: &[Option<String>],
    ) -> Result<(), ContextError> {
        // Create a temporary transform manager for backwards compatibility
        let mut transform_manager = TransformManager::new(param_transforms.len());

        // Register transforms based on string types
        for (idx, transform_opt) in param_transforms.iter().enumerate() {
            if let Some(transform_str) = transform_opt
                && let Some(dist_type) = crate::transform_system::DistributionType::from_str(transform_str)
            {
                transform_manager.register(idx, dist_type);
            }
        }

        Self::handle_sample_with_manager(
            ctx,
            name,
            distribution,
            param_idx,
            param_values_value,
            param_values_f64,
            &transform_manager,
        )
    }
}
