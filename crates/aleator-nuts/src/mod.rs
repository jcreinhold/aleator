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
//! ```rust,no_run
//! use aleator::nuts::{NutsSampler, NutsConfig, NUTSAutodiffAdapter};
//! use aleator::autodiff::GradientContext;
//! use aleator::linalg::ParameterVector;
//! use aleator::autodiff::api::distributions::normal;
//! use aleator_core::{ContextError, Program};
//!
//! // Define probability model as a Program
//! #[derive(Clone)]
//! struct NormalModel;
//!
//! impl Program<GradientContext> for NormalModel {
//!     type Output = f64;
//!
//!     fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
//!         let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
//!         let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?;
//!         ctx.observe("x", &normal(mu.clone(), sigma.clone()), 1.5)?; // observed data
//!         Ok(mu.as_f64())
//!     }
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Create adapter and sampler
//! let adapter = NUTSAutodiffAdapter::new(NormalModel, 2);
//! let mut sampler = NutsSampler::new(2, NutsConfig::default())?;
//!
//! // Run NUTS sampling
//! let initial_position = ParameterVector::from_slice(&[0.0, 1.0]);
//! let results = sampler.run(
//!     initial_position,
//!     1000,                // warmup iterations
//!     2000,                // sampling iterations
//!     &adapter,
//! )?;
//!
//! // Analyze results (use debug format for diagnostics)
//! println!("{:?}", results.diagnostics);
//! # Ok(())
//! # }
//! ```
//!
//! ## Advanced Usage
//!
//! For more control over the sampling process:
//!
//! ```rust,no_run
//! use aleator::nuts::{NutsSampler, NutsConfig, NUTSAutodiffAdapter};
//! use aleator::autodiff::GradientContext;
//! use aleator::linalg::ParameterVector;
//! use aleator::autodiff::api::distributions::normal;
//! use aleator_core::{ContextError, Program};
//!
//! # #[derive(Clone)]
//! # struct MyProgram;
//! # impl Program<GradientContext> for MyProgram {
//! #     type Output = f64;
//! #     fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
//! #         let x = ctx.sample("x", &normal(0.0, 1.0))?;
//! #         Ok(x.as_f64())
//! #     }
//! # }
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Create autodiff adapter
//! let adapter = NUTSAutodiffAdapter::new(MyProgram, 1);
//!
//! // Configure sampler
//! let config = NutsConfig {
//!     target_accept_prob: 0.8,
//!     max_tree_depth: 10,
//!     ..Default::default()
//! };
//!
//! // Create and run sampler
//! let mut nuts = NutsSampler::new(1, config)?;
//! let initial_position = ParameterVector::from_slice(&[0.0]);
//! let results = nuts.run(initial_position, 1000, 2000, &adapter)?;
//! # Ok(())
//! # }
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

pub mod algorithm;
pub mod diagnostics;
pub mod dual_averaging;
pub mod error;
pub mod hamiltonian;
pub mod initialization;
pub mod integration;
pub mod iterative_tree;
pub mod leapfrog;
pub mod mass_matrix;
pub mod monitor;
pub mod parallel;
pub mod robust_evaluation;
pub mod sampler;
pub mod step_size_finder;
pub mod trajectory;
pub mod transforms;
pub mod tree;

// Re-export main API for convenient use
pub use diagnostics::{MultiChainDiagnostics, QualityWarning, SamplingMonitor};
pub use dual_averaging::DualAveraging;
pub use error::{NutsError, NutsResult};
pub use hamiltonian::{HamiltonianState, LogProbabilityModel};
pub use initialization::NutsInitializer;
pub use integration::{
    NUTSAutodiffAdapter, record_program_to_graph, record_program_to_trace, record_program_with_dimension,
};
pub use iterative_tree::{BaseTreeBuilder, IterativeTreeBuilder, TreeCombiner, TreeInfo, UturnDetector};
pub use leapfrog::LeapfrogIntegrator;
pub use mass_matrix::{AdaptationWindow, MassMatrixAdapter, WindowType, WindowedAdapter};
pub use monitor::{AdaptiveTerminationCallback, PrintProgressCallback, ProgressMonitor, SamplingCallback};
pub use parallel::{ParallelNutsConfig, ParallelNutsResults, run_parallel_nuts};
pub use sampler::{
    InitializationStrategy, NutsConfig, NutsDiagnostics, NutsSampleInfo, NutsSampler, NutsSamplingResults,
};
pub use step_size_finder::{find_reasonable_step_size, validate_step_size};
pub use tree::{TreeBuilder, TreeDiagnostics, TreeResult};

// Re-export from algorithm module for consistent API
pub use algorithm::{
    Nuts, NutsConfig as NutsAlgorithmConfig, NutsError as NutsAlgorithmError, NutsResult as NutsAlgorithmResult,
};
