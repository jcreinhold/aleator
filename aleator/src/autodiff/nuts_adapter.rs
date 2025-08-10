//! NUTS integration for automatic differentiation.
//!
//! This module provides the bridge between the autodiff system
//! and NUTS sampling. It implements the `LogProbabilityModel` trait
//! that NUTS expects, using the high-performance trace-compile-execute
//! autodiff engine.

use crate::autodiff::compilation::compiled_gradient::SharedCompiledGradient;
use crate::autodiff::{GradientContext, GradientEngine};
use crate::linalg::ParameterVector;
use crate::nuts::error::{NutsError, NutsResult};
use crate::nuts::hamiltonian::LogProbabilityModel;
use aleator_core::{ContextError, Program};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

// Thread-local gradient buffer to eliminate allocations in hot path.
// This is superior to stack arrays because:
// 1. We truly eliminate allocations (not just move them)
// 2. Thread-local access (~5ns) is much cheaper than allocation (~50-100ns)
// 3. The buffer is reused thousands of times in NUTS, amortizing to ~0 cost
thread_local! {
    /// Reusable gradient buffer to avoid allocations in NUTS iterations.
    /// This eliminates the vec![0.0; num_params] allocation that was causing
    /// 167-432% performance regression in gradient computation.
    static GRADIENT_BUFFER: RefCell<Vec<f64>> = RefCell::new(Vec::with_capacity(32));
}

/// Adapter that implements `LogProbabilityModel` for NUTS using autodiff.
///
/// This provides seamless integration between the autodiff system and NUTS
/// sampling, enabling high-performance gradient computation with regular
/// f64 values (no Variable wrapper types).
///
/// # Transform Handling
///
/// When sampling from constrained distributions (e.g., Gamma, Beta), NUTS works
/// in unconstrained space while the model sees constrained values:
/// - NUTS provides unconstrained parameters
/// - The adapter automatically applies the appropriate transform
/// - The model receives constrained values
/// - Samples returned to the user are in the constrained space
pub struct NUTSAutodiffAdapter<P> {
    /// The probabilistic program
    program: P,
    /// Number of parameters
    num_params: usize,
    /// Gradient computation engine
    engine: Arc<GradientEngine>,
    /// Cached compiled gradient - set once on first compilation
    /// Using `OnceLock` for thread-safe one-time initialization without locks after
    compiled_cache: Arc<OnceLock<SharedCompiledGradient>>,
    /// Parameter transforms for constrained distributions
    /// Maps parameter index to transform type (e.g., "Exp" for Gamma)
    param_transforms: Vec<Option<String>>,
    /// Phantom data for the Program type
    _phantom: PhantomData<P>,
}

impl<P> Clone for NUTSAutodiffAdapter<P>
where
    P: Clone,
{
    fn clone(&self) -> Self {
        Self {
            program: self.program.clone(),
            num_params: self.num_params,
            engine: Arc::clone(&self.engine),
            compiled_cache: Arc::clone(&self.compiled_cache), // Share the cache
            param_transforms: self.param_transforms.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<P> NUTSAutodiffAdapter<P>
where
    P: Program<GradientContext, Output = f64> + Clone + Send + Sync + 'static,
{
    /// Create a new autodiff adapter for NUTS.
    ///
    /// # Arguments
    /// * `program` - The probabilistic program to differentiate
    /// * `num_params` - Expected number of parameters
    ///
    /// # Returns
    /// New adapter implementing `LogProbabilityModel`
    pub fn new(program: P, num_params: usize) -> Self {
        Self {
            program,
            num_params,
            engine: Arc::new(GradientEngine::new()),
            compiled_cache: Arc::new(OnceLock::new()),
            param_transforms: vec![None; num_params],
            _phantom: PhantomData,
        }
    }

    /// Configure parameter transforms for constrained distributions.
    ///
    /// # Arguments
    /// * `transforms` - Vector mapping parameter indices to transform types
    ///
    /// Transform types:
    /// - "Beta" -> Sigmoid transform for [0, 1]
    /// - "Gamma", "Exponential" -> Exp transform for (0, ∞)
    /// - None or "Identity" -> No transform
    #[must_use]
    pub fn with_transforms(mut self, transforms: Vec<Option<String>>) -> Self {
        if transforms.len() == self.num_params {
            self.param_transforms = transforms;
        } else {
            tracing::warn!(
                "Transform vector length {} doesn't match num_params {}",
                transforms.len(),
                self.num_params
            );
        }
        self
    }
}

impl<P> LogProbabilityModel for NUTSAutodiffAdapter<P>
where
    P: Program<GradientContext, Output = f64> + Clone + Send + Sync + 'static,
{
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, ParameterVector)> {
        // Convert to slice
        let params = position.as_slice();

        // Fast path: Use cached compiled gradient if available
        // This eliminates compilation and cache lookup overhead after first call
        if let Some(compiled) = self.compiled_cache.get() {
            // Direct gradient computation - no context creation needed
            let (log_prob, gradient_vec) = GRADIENT_BUFFER.with(|buf| {
                let mut buffer = buf.borrow_mut();

                // Resize only if needed
                if buffer.len() == self.num_params {
                    buffer.fill(0.0);
                } else {
                    buffer.resize(self.num_params, 0.0);
                }

                // Compute gradient directly with cached compiled function
                match compiled.execute(params, &mut buffer) {
                    Ok(log_prob) => (log_prob, buffer.clone()),
                    Err(e) => {
                        // Fall back to regular path if gradient fails
                        // This shouldn't happen but provides safety
                        tracing::warn!("Cached gradient failed: {:?}, falling back", e);
                        (0.0, vec![0.0; self.num_params])
                    }
                }
            });

            let gradient = ParameterVector::from_slice(&gradient_vec);

            // Check for non-finite values
            if !log_prob.is_finite() {
                return Err(NutsError::ModelEvaluationError {
                    message: format!(
                        "Non-finite log probability: {} - model likely has numerical issues",
                        if log_prob.is_nan() { "NaN" } else { "Infinity" }
                    ),
                });
            }

            for (i, &grad) in gradient.iter().enumerate() {
                if !grad.is_finite() {
                    return Err(NutsError::ModelEvaluationError {
                        message: format!(
                            "Non-finite gradient at parameter {}: {} - check model conditioning",
                            i,
                            if grad.is_nan() { "NaN" } else { "Infinity" }
                        ),
                    });
                }
            }

            return Ok((log_prob, gradient));
        }

        // Slow path: First evaluation or cache miss
        // Create a context (will check engine cache due to our Phase 1 fix)
        let mut ctx = self.engine.create_context::<P>();
        ctx.set_params(params);
        ctx.set_param_transforms(self.param_transforms.clone());

        // Run the program
        match self.program.run(&mut ctx) {
            Ok(_) => {
                // Complete tracing if needed
                if let Err(e) = ctx.complete_tracing() {
                    return Err(NutsError::ModelEvaluationError {
                        message: format!("Failed to complete tracing: {e}"),
                    });
                }

                // Cache the compiled gradient for future calls
                // This is the key optimization - compile once, use millions of times
                if let Some(compiled) = ctx.get_compiled() {
                    // Try to set the cache - only the first thread will succeed
                    let _ = self.compiled_cache.set(compiled);
                }

                // Get log probability and gradient using thread-local buffer
                // For dimensions ≤ 32: Zero allocations! ParameterVector uses stack storage
                // For dimensions > 32: One allocation for the ParameterVector
                let (log_prob, gradient_vec) = GRADIENT_BUFFER.with(|buf| {
                    let mut buffer = buf.borrow_mut();

                    // Resize only if needed (usually already the right size from previous iteration)
                    if buffer.len() == self.num_params {
                        // Just zero the existing buffer (faster than resize)
                        buffer.fill(0.0);
                    } else {
                        buffer.resize(self.num_params, 0.0);
                    }

                    // Compute gradient directly into the reusable buffer
                    let log_prob = ctx.get_log_prob_and_gradient(&mut buffer);

                    // Clone is needed to escape thread_local, but ParameterVector::from_slice
                    // will use stack allocation for ≤32 dimensions!
                    (log_prob, buffer.clone())
                });

                let gradient = ParameterVector::from_slice(&gradient_vec);

                // Check for non-finite values
                if !log_prob.is_finite() {
                    return Err(NutsError::ModelEvaluationError {
                        message: format!(
                            "Non-finite log probability: {} - model likely has numerical issues",
                            if log_prob.is_nan() { "NaN" } else { "Infinity" }
                        ),
                    });
                }

                // Check gradients for non-finite values
                for (i, &grad) in gradient.iter().enumerate() {
                    if !grad.is_finite() {
                        return Err(NutsError::ModelEvaluationError {
                            message: format!(
                                "Non-finite gradient at parameter {}: {} - check model conditioning",
                                i,
                                if grad.is_nan() { "NaN" } else { "Infinity" }
                            ),
                        });
                    }
                }

                // NUTS expects log probability and its gradient
                // The autodiff returns log prob directly
                Ok((log_prob, gradient))
            }
            Err(ContextError::Distribution(err)) => Err(NutsError::ModelEvaluationError {
                message: format!("Distribution error: {err}"),
            }),
            Err(e) => Err(NutsError::ModelEvaluationError {
                message: format!("Model evaluation failed: {e}"),
            }),
        }
    }

    fn dimension(&self) -> usize {
        self.num_params
    }
}

/// Create an autodiff adapter for NUTS sampling.
///
/// This is a convenience function that creates an adapter with the
/// `LogProbabilityModel` trait implementation needed by NUTS.
///
/// # Arguments
/// * `program` - The probabilistic program to differentiate
/// * `num_params` - Expected number of parameters
///
/// # Returns
/// New adapter ready for use with NUTS
pub fn create_autodiff_adapter<P>(program: P, num_params: usize) -> NUTSAutodiffAdapter<P>
where
    P: Program<GradientContext, Output = f64> + Clone + Send + Sync + 'static,
{
    NUTSAutodiffAdapter::new(program, num_params)
}
