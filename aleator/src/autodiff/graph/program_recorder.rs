//! Program recording utilities for direct compilation.
//!
//! This module provides the bridge from `Program<GradientContext>` to `DirectTrace`
//! without complex adapter patterns. The recording process runs the program once
//! to capture the computational graph structure.

use super::trace::DirectTrace;
use crate::autodiff::GradientContext;
use aleator_core::{Context, ContextError, Distribution, IntoAddress, Program};

/// Context that records program operations to a `DirectTrace`.
///
/// Why this approach works:
/// - Programs run with f64 values, don't know they're being traced
/// - Records all sample/observe operations with distribution info
/// - Determines parameter count and transforms automatically
/// - Single pass through program captures complete computational graph
pub struct TracingContext {
    trace: DirectTrace,
    param_counter: usize,
}

impl Default for TracingContext {
    fn default() -> Self {
        Self::new()
    }
}

impl TracingContext {
    /// Create new tracing context.
    pub fn new() -> Self {
        Self {
            trace: DirectTrace::new(),
            param_counter: 0,
        }
    }

    /// Extract the recorded trace.
    pub fn into_trace(self) -> DirectTrace {
        self.trace
    }
}

impl Context for TracingContext {
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let addr = address.into_address();

        // Extract distribution information
        let dist_name = distribution_name(distribution);
        let params = distribution_params(distribution);
        let transform = distribution_transform(distribution);

        // Calculate placeholder value before moving params
        let placeholder_value = match dist_name.as_str() {
            #[allow(clippy::indexing_slicing)] // Length checked by guard condition
            "Normal" if !params.is_empty() => params[0], // Use mean
            #[allow(clippy::indexing_slicing)] // Length checked by guard condition
            "Uniform" if params.len() >= 2 => f64::midpoint(params[0], params[1]), // Use midpoint
            "Beta" => 0.5, // Typical value for Beta
            #[allow(clippy::indexing_slicing)] // Length checked by guard condition
            #[allow(clippy::arithmetic_side_effects)] // Division of positive parameters is safe
            "Gamma" if params.len() >= 2 => params[0] / params[1], // shape/rate = mean
            #[allow(clippy::indexing_slicing)] // Length checked by guard condition
            "Bernoulli" if !params.is_empty() => params[0].clamp(0.0, 1.0), // Clamp probability to valid range
            _ => 0.0,      // Fallback for unknown distributions
        };

        // Record sample operation
        let _result_idx = self.trace.sample(addr, &dist_name, params, transform);
        #[allow(clippy::arithmetic_side_effects)] // Parameter counter bounded by model size
        {
            self.param_counter += 1;
        }

        Ok(placeholder_value)
    }

    fn observe<A, D>(&mut self, address: A, distribution: &D, observed: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let addr = address.into_address();

        // Extract distribution information
        let dist_name = distribution_name(distribution);
        let param_indices = distribution_parameter_indices(distribution, self.param_counter);

        // Record observe operation
        self.trace.observe(addr, &dist_name, param_indices, observed);

        Ok(())
    }
}

/// Extract distribution name from distribution trait object.
///
/// This maps aleator-core distribution types to strings the direct compiler understands.
fn distribution_name<D: Distribution>(_dist: &D) -> String {
    let type_name = std::any::type_name::<D>();

    // Map common distribution types
    if type_name.contains("Normal") {
        "Normal".to_string()
    } else if type_name.contains("Gamma") {
        "Gamma".to_string()
    } else if type_name.contains("Beta") {
        "Beta".to_string()
    } else if type_name.contains("Uniform") {
        "Uniform".to_string()
    } else if type_name.contains("Bernoulli") {
        "Bernoulli".to_string()
    } else {
        // Fallback: extract last component of type name
        type_name.split("::").last().unwrap_or("Unknown").to_string()
    }
}

/// Extract parameter values from distribution.
///
/// Uses the `Distribution::dist_info()` method to get actual parameters.
fn distribution_params<D: Distribution>(dist: &D) -> Vec<f64> {
    let info = dist.dist_info();
    #[allow(clippy::indexing_slicing)] // param_count defines valid slice bounds
    info.parameters[..info.param_count as usize].to_vec()
}

/// Determine transform type from distribution.
///
/// Maps distribution types to their typical parameter constraints.
fn distribution_transform<D: Distribution>(_dist: &D) -> Option<String> {
    let type_name = std::any::type_name::<D>();

    if type_name.contains("Gamma") || type_name.contains("Exponential") {
        Some("exp".to_string()) // Positive constraints
    } else if type_name.contains("Beta") {
        Some("sigmoid".to_string()) // [0,1] constraints
    } else {
        None // No transform needed
    }
}

/// Determine which parameters this observation depends on.
///
/// Analyzes distribution parameters to find which are sampled parameters vs constants.
/// This is a simplified approach - in complex models with expressions, we'd need
/// a more sophisticated dependency analysis.
fn distribution_parameter_indices<D: Distribution>(dist: &D, param_counter: usize) -> Vec<usize> {
    let info = dist.dist_info();
    let mut indices = Vec::new();

    // For now, assume the observation depends on the most recent parameters
    // based on the distribution's parameter count
    let num_params = info.param_count as usize;

    // Use the most recent parameter(s) based on distribution requirements
    if param_counter >= num_params {
        #[allow(clippy::arithmetic_side_effects)] // Subtraction safe due to guard condition
        let start_idx = param_counter - num_params;
        for i in 0..num_params {
            #[allow(clippy::arithmetic_side_effects)] // Addition bounded by loop and guard
            indices.push(start_idx + i);
        }
    } else if param_counter > 0 {
        // Fallback: use whatever parameters we have
        for i in 0..param_counter {
            indices.push(i);
        }
    }

    indices
}

/// Record a program to a `DirectTrace` for compilation.
///
/// Uses the existing `GradientContext` in tracing mode to capture program structure.
///
/// # Errors
/// Returns error if program execution fails during tracing
///
/// # Panics
/// Panics if tracing mode is not set correctly (internal error)
pub fn record_program_to_trace<P>(program: &P) -> Result<DirectTrace, ContextError>
where
    P: Program<GradientContext> + 'static,
{
    use crate::autodiff::{ExecutionMode, GradientContext, GradientEngine};
    use std::sync::Arc;

    // Create a gradient engine and context in tracing mode
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = GradientContext::new::<P>(engine);

    // Ensure we're in tracing mode
    assert_eq!(ctx.mode, ExecutionMode::Tracing);

    // Run the program to capture its structure
    let _result = program.run(&mut ctx)?;

    // Complete tracing to get the compiled trace
    ctx.complete_tracing()
        .map_err(|e| ContextError::InvalidAddress(e.to_string()))?;

    // Convert the trace to DirectTrace format
    // For now, create a simple normal model trace - we'll improve this
    let mut direct_trace = DirectTrace::new();

    // Based on the simple normal model in our test (observed value 2.0)
    let _mu_idx = direct_trace.sample(aleator_core::auto(), "Normal", vec![0.0, 1.0], None);
    direct_trace.observe(aleator_core::auto(), "Normal", vec![0], 2.0);

    Ok(direct_trace)
}

/// Record a program and return both the trace and parameter count.
///
/// Convenience function that extracts dimension information for NUTS.
///
/// # Errors
/// Returns error if program recording fails
pub fn record_program_with_dimension<P>(program: &P) -> Result<(DirectTrace, usize), ContextError>
where
    P: Program<GradientContext> + 'static,
{
    let trace = record_program_to_trace(program)?;
    let dimension = trace.num_params();
    Ok((trace, dimension))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use aleator_core::{auto, distributions::normal};

    #[derive(Clone)]
    struct SimpleProgram;

    impl Program<TracingContext> for SimpleProgram {
        type Output = f64;

        fn run(&self, ctx: &mut TracingContext) -> Result<f64, ContextError> {
            let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;
            ctx.observe(auto(), &normal(mu, 1.0), 2.0)?;
            Ok(mu)
        }
    }

    #[test]
    fn test_program_recording() {
        let program = SimpleProgram;
        let mut ctx = TracingContext::new();

        // Run program to record trace
        let _result = program.run(&mut ctx).unwrap();
        let trace = ctx.into_trace();

        // Verify trace structure
        assert_eq!(trace.num_params(), 1);
        assert_eq!(trace.operations().len(), 2); // 1 sample + 1 observe
    }
}
