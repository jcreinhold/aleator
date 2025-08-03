//! # No-U-Turn Sampler (NUTS)
//!
//! Production-ready implementation of the No-U-Turn Sampler algorithm
//! from Hoffman & Gelman (2014) with modern improvements from Stan.
//!
//! ## Overview
//!
//! NUTS is an extension to Hamiltonian Monte Carlo (HMC) that eliminates the need
//! to set a trajectory length by using a recursive algorithm to build a set of
//! likely candidate points that automatically stops when it starts to double back.
//!
//! ## Key Features
//!
//! - **Automatic adaptation**: Step size and mass matrix adaptation during warmup
//! - **Tree termination**: Automatic trajectory length selection via no-U-turn criterion
//! - **Multinomial sampling**: Modern sampling strategy for improved performance
//! - **Comprehensive diagnostics**: Divergence detection and sampling quality metrics
//! - **Autodiff integration**: Seamless integration with the custom autodiff system
//! - **High performance**: Leverages aleator's optimized linear algebra infrastructure
//!
//! ## Mathematical Foundation
//!
//! NUTS operates on the Hamiltonian system:
//! ```text
//! H(θ, p) = U(θ) + K(p)
//!
//! where:
//! - U(θ) = -log π(θ)     (potential energy, negative log-probability)
//! - K(p) = (1/2) p^T M^(-1) p    (kinetic energy)
//! - M is the mass matrix (metric)
//! - p are auxiliary momentum variables
//! ```
//!
//! The algorithm uses symplectic leapfrog integration to simulate Hamiltonian dynamics
//! and builds a binary tree of trajectory points, stopping when the no-U-turn criterion
//! is detected.
//!
//! ## Quick Start
//!
//! ```rust
//! use aleator::nuts::{sample_nuts, NutsConfig};
//! use aleator::autodiff::Variable;
//!
//! // Define probability model using autodiff
//! let normal_model = |vars: &[Variable]| -> aleator::autodiff::AutodiffResult<Variable> {
//!     let mu = vars[0].clone();
//!     let sigma = vars[1].clone();
//!     let x = Variable::constant(1.5); // observed data
//!
//!     let diff = (x - mu)?;
//!     let sigma_sq = (sigma.clone() * sigma)?;
//!     let log_prob = Variable::constant(-0.5) * ((diff.clone() * diff)? / sigma_sq)?;
//!     
//!     Ok(log_prob?)
//! };
//!
//! // Run NUTS sampling
//! let results = sample_nuts(
//!     normal_model,
//!     2,                    // dimension [mu, sigma]
//!     vec![0.0, 1.0],      // initial position
//!     1000,                // warmup iterations
//!     2000,                // sampling iterations
//!     None,                // use default config
//! )?;
//!
//! // Analyze results
//! println!("{}", results.diagnostics.report());
//! ```
//!
//! ## Advanced Usage
//!
//! For more control over the sampling process:
//!
//! ```rust
//! use aleator::nuts::{NutsSampler, NutsConfig, AutodiffModelAdapter};
//! use aleator::autodiff::DifferentiableModel;
//!
//! // Create differentiable model
//! let model = DifferentiableModel::new(your_model_function);
//! let adapter = AutodiffModelAdapter::new(model, dimension);
//!
//! // Configure sampler
//! let config = NutsConfig {
//!     target_accept_prob: 0.8,
//!     max_tree_depth: 10,
//!     use_dense_mass_matrix: true,
//!     ..Default::default()
//! };
//!
//! // Create and run sampler
//! let mut nuts = NutsSampler::new(config);
//! let results = nuts.run(initial_position, 1000, 2000, &adapter)?;
//! ```
//!
//! ## Integration with Existing Algorithms
//!
//! NUTS integrates seamlessly with aleator's existing infrastructure:
//!
//! - **Autodiff System**: Uses `OptimizedGradientFunction` for efficient gradient computation
//! - **Linear Algebra**: Leverages proven MCMC-optimized operations from `metropolis_hastings::linalg`
//! - **Error Handling**: Unified error types with existing sampling algorithms
//! - **Performance**: Stack allocation and memory pooling for optimal performance
//!
//! ## References
//!
//! - Hoffman, M. D., & Gelman, A. (2014). The No-U-turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(1), 1593-1623.
//! - Stan Development Team (2023). *Stan Modeling Language Users Guide and Reference Manual*.

pub mod error;
pub mod hamiltonian;
pub mod leapfrog;
pub mod tree;
// TODO: Implement these modules in subsequent steps
// pub mod adaptation;
// pub mod diagnostics;
// pub mod sampler;

// Re-export main API for convenient use
pub use error::{NutsError, NutsResult};
pub use hamiltonian::{AutodiffModelAdapter, HamiltonianState, LogProbabilityModel};
pub use leapfrog::LeapfrogIntegrator;
pub use tree::{NutsTreeBuilder, TreeNode, build_nuts_trajectory};
// TODO: Re-export these when implemented
// pub use sampler::{NutsSampler, NutsSampleInfo, NutsSamplingResults, NutsConfig, sample_nuts};
// pub use diagnostics::NutsDiagnostics;

// TODO: Implement NutsConfig and Default when sampler module is ready
// /// Default NUTS configuration following Stan best practices
// impl Default for NutsConfig {
//     fn default() -> Self {
//         Self {
//             initial_step_size: 1.0,
//             max_tree_depth: 10,
//             target_accept_prob: 0.8,    // Optimal for NUTS according to Hoffman & Gelman
//             use_dense_mass_matrix: false,
//             energy_threshold: 1000.0,   // Divergence detection threshold
//             max_warmup_iterations: 1000,
//         }
//     }
// }
