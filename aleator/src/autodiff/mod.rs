//! # Automatic Differentiation for Probabilistic Programming
//!
//! This module provides efficient reverse-mode automatic differentiation
//! optimized for NUTS sampling in probabilistic programming.
//!
//! ## Quick Start
//!
//! ```rust
//! use aleator::autodiff::{grad, Variable};
//!
//! // Define a probability model using Variable types
//! let normal_log_prob = |vars: &[Variable]| -> Result<Variable, _> {
//!     let mu = vars[0].clone();
//!     let sigma = vars[1].clone();
//!     let x = Variable::constant(1.5); // observed data
//!
//!     let diff = (x - mu)?;
//!     let log_prob = Variable::constant(-0.5) *
//!         ((diff.clone() * diff)? / (sigma.clone() * sigma)?)?;
//!     Ok(log_prob?)
//! };
//!
//! // Create gradient function
//! let grad_fn = grad(normal_log_prob);
//!
//! // Compute value and gradient
//! let (value, gradient) = grad_fn(&[0.0, 1.0]).unwrap();
//! println!("Log-prob: {}, Gradient: {:?}", value, gradient);
//! ```
//!
//! ## Integration with Samplers
//!
//! For existing MCMC/SMC samplers, use `DifferentiableModel::evaluate()`.
//! For NUTS, use `DifferentiableModel::evaluate_with_gradient()`.

pub mod error;
pub mod function_transform;
pub mod memory_pool;
pub mod nuts_optimization;
pub mod tape;
pub mod variable;

// New invisible autodiff implementation (in development)
pub mod invisible;

// NUTS adapter for invisible autodiff
pub mod nuts_adapter;

// NUTS integration adapter for invisible autodiff
pub mod invisible_nuts_adapter;

// Re-export main API
pub use error::{AutodiffError, AutodiffResult};
pub use function_transform::{DifferentiableModel, compute_value_and_gradient, grad, scalar_gradient};
pub use nuts_adapter::{InvisibleNutsAdapter, create_nuts_adapter};
pub use nuts_optimization::{OptimizedGradientFunction, create_nuts_gradient};
pub use variable::Variable;
