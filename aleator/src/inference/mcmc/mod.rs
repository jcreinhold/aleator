//! Markov Chain Monte Carlo (MCMC) algorithms.
//!
//! This module provides implementations of various MCMC algorithms for Bayesian inference.
//! All algorithms implement the `MCMCSampler` trait for consistent interfaces.
//!
//! # Available Algorithms
//!
//! - **Metropolis-Hastings**: Classic random-walk MCMC with tunable step size
//! - **HMC**: Hamiltonian Monte Carlo (see aleator-tensor crate)
//! - **NUTS**: No U-Turn Sampler (see aleator-tensor crate)
//!
//! # Examples
//!
//! ```rust
//! use aleator::inference::mcmc::{MetropolisHastings, MCMCSampler};
//! use aleator::inference::MCMCConfig;
//! use aleator::context::Context;
//! use aleator_core::distributions::{beta, bernoulli};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Create MCMC sampler
//! let mcmc = MetropolisHastings::new(0.1)?;
//! let config = MCMCConfig::new().chains(4).warmup(1000).samples(2000);
//!
//! // Sample from Beta-Bernoulli model
//! let result = mcmc.sample(|ctx: &mut Context| {
//!     let theta = ctx.sample("theta", &beta(1.0, 1.0))?;
//!     ctx.observe("obs", &bernoulli(theta), 1.0)?;
//!     Ok(theta)
//! }, config)?;
//!
//! println!("Convergence: R-hat = {:.3}", result.diagnostics.r_hat);
//! # Ok(())
//! # }
//! ```

pub mod compact_distribution;
pub mod convergence;
pub mod metropolis_hastings;
pub mod traits;

// Re-export main types
pub use compact_distribution::CompactDistribution;
pub use metropolis_hastings::MetropolisHastings;
pub use traits::{MCMCSampler, ScalarState};
