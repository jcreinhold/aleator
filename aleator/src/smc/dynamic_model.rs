//! Adapter to make dynamic models work with SMC.
//!
//! This module provides infrastructure for models where the set of random
//! variables changes over time, enabling proper particle filtering for
//! dynamic probabilistic programs.

use super::context::SMCContext;
use super::trace::SMCTrace;
use super::trace_generator::TraceGenerator;
use aleator_core::ContextError;
use std::marker::PhantomData;

/// Adapter to make dynamic models work with SMC.
///
/// Wraps a model function and provides trace generation support for
/// addresses that appear at different time steps.
pub struct DynamicModelAdapter<F, T, O> {
    model: F,
    phantom: PhantomData<(T, O)>,
}

impl<F, T, O> DynamicModelAdapter<F, T, O>
where
    F: Fn(&mut SMCContext, &O, Option<&T>, usize) -> Result<T, ContextError> + Send + Sync,
    T: Clone + Send + Sync,
    O: Sync,
{
    /// Create a new dynamic model adapter.
    pub const fn new(model: F) -> Self {
        Self {
            model,
            phantom: PhantomData,
        }
    }

    /// Run model with dynamic trace support.
    ///
    /// If a previous trace is provided, it will be set up for lazy replay
    /// with a generator that understands time evolution.
    ///
    /// # Errors
    ///
    /// Returns error if the model function returns an error.
    pub fn run_with_dynamic_support(
        &self,
        ctx: &mut SMCContext,
        obs: &O,
        prev_state: Option<&T>,
        time: usize,
        prev_trace: Option<&SMCTrace>,
    ) -> Result<T, ContextError> {
        // If we have a previous trace, set it up for replay with a generator
        if let Some(trace) = prev_trace {
            // Create a generator that knows about time evolution
            let generator = create_time_evolution_generator(time);
            ctx.set_replay_trace_with_generator(trace.clone(), generator);
        }

        // Run the model
        (self.model)(ctx, obs, prev_state, time)
    }
}

/// Create a generator that understands common time evolution patterns.
///
/// This generator can provide values for addresses that follow common
/// naming patterns in time series models.
fn create_time_evolution_generator(current_time: usize) -> Box<dyn TraceGenerator> {
    // For now, use a simple time-indexed generator
    // In the future, this could be enhanced with more sophisticated patterns
    Box::new(TimeEvolutionGenerator::new(current_time))
}

/// Generator for time-evolving models.
///
/// Understands common patterns like `x_t{time}` addresses.
#[derive(Debug, Clone)]
pub struct TimeEvolutionGenerator {
    #[allow(dead_code)]
    current_time: usize,
}

impl TimeEvolutionGenerator {
    /// Create a new time evolution generator for the given time step.
    pub const fn new(current_time: usize) -> Self {
        Self { current_time }
    }
}

impl TraceGenerator for TimeEvolutionGenerator {
    fn generate(&self, _address: &aleator_core::Address) -> Option<(f64, f64)> {
        // For now, return None - addresses will be sampled fresh
        // In a more sophisticated implementation, this could:
        // - Predict likely values based on time series patterns
        // - Use domain knowledge about the model structure
        // - Implement proposal distributions for better efficiency
        None
    }

    fn clone_box(&self) -> Box<dyn TraceGenerator> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_core::Context;
    use aleator_core::distributions::normal;

    #[test]
    fn test_dynamic_model_adapter() {
        #[allow(clippy::trivially_copy_pass_by_ref)] // Required by DynamicModelAdapter trait bounds
        fn model(ctx: &mut SMCContext, obs: &f64, prev: Option<&f64>, t: usize) -> Result<f64, ContextError> {
            // Sample that depends on time
            let x = if t == 0 {
                ctx.sample("x", &normal(0.0, 1.0))?
            } else {
                let prev_x = prev.unwrap();
                ctx.sample(format!("x_t{t}"), &normal(*prev_x, 0.1))?
            };
            ctx.observe("obs", &normal(x, 0.1), *obs)?;
            Ok(x)
        }

        let adapter = DynamicModelAdapter::new(|ctx, obs: &f64, prev, t| model(ctx, obs, prev, t));
        let mut ctx = SMCContext::new();

        // Should work for t=0
        let result = adapter.run_with_dynamic_support(&mut ctx, &1.0, None, 0, None).unwrap();
        assert!(result.is_finite());

        // Should work for t=1 with previous state
        let mut ctx2 = SMCContext::new();
        let trace = ctx.clone_trace();
        let result2 = adapter
            .run_with_dynamic_support(&mut ctx2, &1.0, Some(&result), 1, Some(&trace))
            .unwrap();
        assert!(result2.is_finite());
    }
}
