//! Forward sampling API.
//!
//! Provides prior predictive sampling through a minimal interface.

use crate::algorithm::ForwardSampling;
use aleator_model::{ContextError, Program};

// Re-export internal types with cleaner names
pub use crate::config::ForwardConfig;
pub use crate::context::ForwardContext;
pub use crate::error::ForwardError;
pub use crate::result::ForwardResult;

/// Run forward sampling on a probabilistic model.
///
/// This is the single entry point for all forward sampling. Pass a model and
/// configuration to get prior predictive samples.
///
/// # Example
/// ```rust,ignore
/// use aleator_forward::{forward, ForwardConfig};
///
/// let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> {
///     let mu = ctx.sample(&normal(0.0, 10.0))?;
///     let sigma = ctx.sample(&uniform(0.1, 5.0))?;
///     ctx.sample(&normal(mu, sigma))
/// };
///
/// // Use default configuration
/// let result = forward(model, ForwardConfig::default())?;
///
/// // Or customize configuration
/// let config = ForwardConfig::new(10_000).with_seed(42);
/// let result = forward(model, config)?;
///
/// // Access samples
/// println!("Mean: {:.3}",
///     result.samples.iter().sum::<f64>() / result.samples.len() as f64);
/// ```
///
/// # Errors
///
/// Returns `ForwardError` if:
/// - The model function returns an error during execution
/// - Program execution fails at any sample
#[allow(clippy::needless_pass_by_value)] // Kept for API consistency
pub fn forward<F>(model: F, config: ForwardConfig) -> Result<ForwardResult<f64>, ForwardError>
where
    F: Fn(&mut ForwardContext) -> Result<f64, ContextError>,
{
    // Wrap the closure in a Program adapter
    struct ClosureAdapter<F> {
        closure: F,
    }

    impl<F> Program<ForwardContext> for ClosureAdapter<F>
    where
        F: Fn(&mut ForwardContext) -> Result<f64, ContextError>,
    {
        type Output = f64;

        fn run(&self, ctx: &mut ForwardContext) -> Result<f64, ContextError> {
            (self.closure)(ctx)
        }
    }

    let program = ClosureAdapter { closure: model };

    // Use the existing implementation
    let sampler = ForwardSampling::new();
    sampler.sample(&program, &config)
}
