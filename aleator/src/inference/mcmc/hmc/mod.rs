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
//! # Example
//!
//! ```rust,ignore
//! use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
//! use aleator_core::backend::burn::BurnBackend;
//! use burn::backend::{Autodiff, NdArray};
//!
//! type Backend = BurnBackend<Autodiff<NdArray>>;
//! let backend = Backend::new();
//!
//! let hmc = HMC::new(HMCConfig::default());
//! ```

mod affinity;
mod chain_runner;
mod config;
mod divergence;
mod leapfrog;
mod mass_matrix;
mod memory_pool;
mod sampler;
mod state;
mod thread_pool;

pub use config::{HMCConfig, MassMatrixType};
pub use sampler::HMC;

// Re-export internal types
pub use affinity::{AffinityStrategy, NumaPolicy, PerformanceConfig};
pub use chain_runner::run_chain_with_state;
pub use leapfrog::LeapfrogIntegrator;
pub use mass_matrix::MassMatrix;
pub use memory_pool::{MemoryPool, TransformWorkspace};
pub use state::PhaseState;
pub use thread_pool::{ChainConfig, ChainResult, HMCThreadPool, HMCThreadState};
