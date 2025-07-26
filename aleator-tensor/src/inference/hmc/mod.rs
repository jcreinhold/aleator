//! Hamiltonian Monte Carlo (HMC) sampler.
//!
//! HMC uses Hamiltonian dynamics to propose new states, enabling efficient
//! exploration of high-dimensional posterior distributions. This implementation
//! requires a gradient backend for automatic differentiation.
//!
//! # Mathematical Foundation
//!
//! HMC operates on an extended phase space (q, p) where:
//! - q represents the position (parameters)
//! - p represents the momentum (auxiliary variables)
//!
//! The Hamiltonian H(q, p) = U(q) + K(p) where:
//! - U(q) = -log π(q) is the potential energy
//! - K(p) = (1/2)p^T M^(-1) p is the kinetic energy
//!
//! # Parallel Execution
//!
//! This module provides two parallel execution strategies:
//!
//! 1. **Simple parallel** (`sample`): Uses shared Arc references, suitable for
//!    models with minimal shared state
//! 2. **Isolated parallel** (`sample_parallel_isolated`): Complete thread isolation
//!    for maximum performance (3-4x speedup)
//!
//! # Example
//!
//! ```rust,ignore
//! use aleator_tensor::inference::{HMC, HMCConfig};
//! use aleator_tensor::backend::BurnBackend;
//! use burn::backend::{Autodiff, NdArray};
//!
//! type Backend = BurnBackend<Autodiff<NdArray>>;
//! let backend = Backend::new();
//!
//! let hmc = HMC::new(HMCConfig::default());
//! ```
//!
//! # Performance Warning
//!
//! HMC is 240x slower than Metropolis-Hastings for typical software
//! engineering use cases. Use HMC only when:
//! - You have high-dimensional posteriors (>50 parameters)
//! - Gradient information significantly improves convergence
//! - The 240x performance penalty is acceptable

mod config;
mod divergence;
mod leapfrog;
mod mass_matrix;
mod sampler;
mod state;

mod parallel_isolated;

pub use config::{HMCConfig, MassMatrixType};
pub use sampler::HMC;

// Re-export internal types that may be useful for advanced usage
pub use leapfrog::LeapfrogIntegrator;
pub use mass_matrix::MassMatrix;
pub use state::PhaseState;

// Re-export parallel execution utilities
pub use parallel_isolated::{BackendFactory, DefaultBackendFactory, ProgramFactory};
