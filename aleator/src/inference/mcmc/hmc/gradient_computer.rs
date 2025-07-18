//! Gradient computation for HMC using the Burn backend
//!
//! This module provides implementations of gradient computation that bridge
//! between Aleator's scalar types and Burn's autodiff capabilities.

use crate::bridge::{BridgeError, ScalarBackendBridge};
use crate::inference::mcmc::hmc::{EvaluatorError, ProgramEvaluator};
use crate::inference::mcmc::hmc::gradient::{GradientComputer, GradientError};
use crate::scalar::Scalar;
use std::fmt::Debug;

#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::{BurnBackend, BurnScalar, GradientBackend};

#[cfg(feature = "burn-backend")]
use aleator_core::backend::ComputationBackend;

#[cfg(feature = "burn-backend")]
use burn::prelude::Backend;

/// Gradient computer using Burn autodiff backend that bridges between
/// Aleator's ProgramEvaluator and Burn's gradient computation
#[cfg(feature = "burn-backend")]
#[derive(Debug)]
pub struct BurnGradientComputer<S, B, Bridge>
where
    S: Scalar,
    B: Backend,
    BurnBackend<B>: GradientBackend,
    Bridge: ScalarBackendBridge<S, BurnBackend<B>>,
{
    evaluator: ProgramEvaluator<S>,
    bridge: Bridge,
    _phantom: std::marker::PhantomData<B>,
}

#[cfg(feature = "burn-backend")]
impl<S, B, Bridge> BurnGradientComputer<S, B, Bridge>
where
    S: Scalar,
    B: Backend,
    BurnBackend<B>: GradientBackend,
    Bridge: ScalarBackendBridge<S, BurnBackend<B>, BackendScalar = BurnScalar<B>>,
{
    /// Create a new Burn gradient computer
    pub const fn new(evaluator: ProgramEvaluator<S>, bridge: Bridge) -> Self {
        Self {
            evaluator,
            bridge,
            _phantom: std::marker::PhantomData,
        }
    }
    
    /// Convert parameters to backend representation
    fn to_backend_params(&self, parameters: &[S]) -> Result<Vec<BurnScalar<B>>, GradientError> {
        self.bridge.vec_to_backend(parameters)
            .map_err(|e| GradientError::ComputationFailed { 
                details: format!("Failed to convert parameters to backend: {}", e)
            })
    }
    
    /// Convert gradients from backend representation
    fn from_backend_grads(&self, gradients: &[BurnScalar<B>]) -> Result<Vec<S>, GradientError> {
        self.bridge.vec_from_backend(gradients)
            .map_err(|e| GradientError::ComputationFailed {
                details: format!("Failed to convert gradients from backend: {}", e)
            })
    }
}

#[cfg(feature = "burn-backend")]
impl<S, B, Bridge> GradientComputer<BurnBackend<B>> for BurnGradientComputer<S, B, Bridge>
where
    S: Scalar,
    B: Backend,
    BurnBackend<B>: GradientBackend,
    Bridge: ScalarBackendBridge<S, BurnBackend<B>, BackendScalar = BurnScalar<B>>,
{
    fn compute_log_prob_and_gradient(
        &self,
        parameters: &[BurnScalar<B>],
    ) -> Result<(BurnScalar<B>, Vec<BurnScalar<B>>), GradientError> {
        // Validate dimension
        if parameters.len() != self.evaluator.num_parameters() {
            return Err(GradientError::DimensionMismatch {
                expected: self.evaluator.num_parameters(),
                actual: parameters.len(),
            });
        }
        
        // Convert from backend scalars to user scalars
        let user_params: Vec<S> = self.bridge.vec_from_backend(parameters)
            .map_err(|e| GradientError::ComputationFailed {
                details: format!("Failed to convert parameters from backend: {}", e)
            })?;
        
        // TODO: This is where we need to integrate with Burn's autodiff
        // For now, we'll use finite differences as a placeholder
        let log_prob_value = self.evaluator.log_prob(&user_params)
            .map_err(|e| GradientError::Context(e.into()))?;
        
        // Convert log probability to backend
        let backend_log_prob = self.bridge.to_backend(&log_prob_value)
            .map_err(|e| GradientError::ComputationFailed {
                details: format!("Failed to convert log prob to backend: {}", e)
            })?;
        
        // Compute gradients using finite differences (placeholder)
        let epsilon = 1e-8;
        let mut gradients = Vec::with_capacity(parameters.len());
        
        for i in 0..parameters.len() {
            let mut params_plus = user_params.clone();
            params_plus[i] = S::from_f64(params_plus[i].to_f64() + epsilon);
            
            let f_plus = self.evaluator.log_prob(&params_plus)
                .map_err(|e| GradientError::Context(e.into()))?;
            
            let grad_i = (f_plus.to_f64() - log_prob_value.to_f64()) / epsilon;
            let backend_grad = BurnBackend::<B>::from_f64(grad_i);
            
            // Check for invalid gradient
            if !BurnBackend::<B>::is_finite(&backend_grad) {
                return Err(GradientError::InvalidGradient);
            }
            
            gradients.push(backend_grad);
        }
        
        Ok((backend_log_prob, gradients))
    }
    
    fn parameter_dimension(&self) -> usize {
        self.evaluator.num_parameters()
    }
}

/// Context conversion error wrapper
#[derive(Debug)]
struct ContextErrorWrapper(crate::context::ContextError);

impl From<EvaluatorError> for ContextErrorWrapper {
    fn from(err: EvaluatorError) -> Self {
        use crate::context::ContextError;
        let ctx_err = match err {
            EvaluatorError::ProgramError(s) => ContextError::SampleError(s),
            EvaluatorError::DimensionMismatch { .. } => ContextError::InvalidTrace(err.to_string()),
            EvaluatorError::ParameterNotFound(s) => ContextError::InvalidTrace(format!("Parameter not found: {}", s)),
            EvaluatorError::InvalidTrace(s) => ContextError::InvalidTrace(s),
        };
        ContextErrorWrapper(ctx_err)
    }
}

impl From<ContextErrorWrapper> for GradientError {
    fn from(wrapper: ContextErrorWrapper) -> Self {
        GradientError::Context(wrapper.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::SimpleScalar;
    use crate::normal;
    use crate::context::Context;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    
    #[derive(Clone)]
    struct QuadraticProgram;
    
    impl crate::inference::Program<SimpleScalar> for QuadraticProgram {
        type Output = SimpleScalar;
        
        fn call(&self, context: &mut Context<SimpleScalar>) -> Result<Self::Output, crate::context::ContextError> {
            // Simple quadratic: -0.5 * x^2 (like Normal(0, 1) log prob)
            let x = context.sample("x", &normal(0.0, 1.0))?;
            Ok(x)
        }
    }
    
    #[test]
    fn test_finite_difference_gradient() {
        let program = QuadraticProgram;
        let mut rng = StdRng::seed_from_u64(42);
        let evaluator = ProgramEvaluator::new(&program, &mut rng).unwrap();
        
        let grad_computer = FiniteDifferenceGradient::new(evaluator);
        
        // Test at x = 1.0
        let params = vec![SimpleScalar::from_f64(1.0)];
        let gradient = grad_computer.gradient(&params).unwrap();
        
        // For Normal(0,1) log prob, gradient should be -x = -1.0
        assert!((gradient[0].to_f64() - (-1.0)).abs() < 1e-6);
        
        // Test at x = -2.0
        let params = vec![SimpleScalar::from_f64(-2.0)];
        let gradient = grad_computer.gradient(&params).unwrap();
        
        // Gradient should be -(-2.0) = 2.0
        assert!((gradient[0].to_f64() - 2.0).abs() < 1e-6);
    }
    
    #[test]
    fn test_value_and_gradient() {
        let program = QuadraticProgram;
        let mut rng = StdRng::seed_from_u64(42);
        let evaluator = ProgramEvaluator::new(&program, &mut rng).unwrap();
        
        let grad_computer = FiniteDifferenceGradient::new(evaluator.clone());
        
        let params = vec![SimpleScalar::from_f64(0.5)];
        let (value, gradient) = grad_computer.value_and_gradient(&params).unwrap();
        
        // Check value matches direct evaluation
        let direct_value = evaluator.log_prob(&params).unwrap();
        assert!((value.to_f64() - direct_value.to_f64()).abs() < 1e-10);
        
        // Check gradient
        assert!((gradient[0].to_f64() - (-0.5)).abs() < 1e-6);
    }
}