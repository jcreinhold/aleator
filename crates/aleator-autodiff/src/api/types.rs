//! Common types for the autodiff API.

/// Result of automatic differentiation computation.
///
/// Contains the log probability, gradients, and constrained parameters
/// computed by the JIT compiler in a single evaluation.
#[derive(Debug, Clone)]
pub struct ComputationResult {
    /// Log probability of the model at the given position
    pub log_prob: f64,

    /// Gradient with respect to unconstrained parameters (includes Jacobian adjustment)
    pub gradients: Vec<f64>,

    /// Parameters transformed to constrained space
    pub constrained_params: Vec<f64>,
}

impl ComputationResult {
    /// Create a new computation result.
    pub fn new(log_prob: f64, gradients: Vec<f64>, constrained_params: Vec<f64>) -> Self {
        Self {
            log_prob,
            gradients,
            constrained_params,
        }
    }

    /// Destructure into tuple for backward compatibility.
    pub fn into_tuple(self) -> (f64, Vec<f64>, Vec<f64>) {
        (self.log_prob, self.gradients, self.constrained_params)
    }
}
