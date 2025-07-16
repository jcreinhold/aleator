//! Markov Chain Monte Carlo (MCMC) algorithms.
//!
//! This module provides implementations of various MCMC algorithms for Bayesian inference.
//! All algorithms implement the `MCMCSampler` trait for consistent interfaces.
//!
//! # Available Algorithms
//!
//! - **Metropolis-Hastings**: Classic random-walk MCMC with tunable step size
//! - **HMC**: Hamiltonian Monte Carlo (future implementation)
//! - **NUTS**: No U-Turn Sampler (future implementation)
//!
//! # Examples
//!
//! ```rust
//! use aleator::inference::mcmc::{MetropolisHastings, MCMCSampler};
//! use aleator::inference::MCMCConfig;
//! use aleator::{beta, bernoulli, Context};
//! use aleator::scalar::{SimpleScalar, Scalar};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Create MCMC sampler
//! let mcmc = MetropolisHastings::new(0.1)?;
//! let config = MCMCConfig::new().chains(4).warmup(1000).samples(2000);
//!
//! // Sample from Beta-Bernoulli model
//! let result = mcmc.sample(|ctx: &mut Context<SimpleScalar>| {
//!     let theta = ctx.sample("theta", &beta(1.0, 1.0))?;
//!     ctx.observe("obs", &bernoulli(theta.to_f64()), 1.0)?;
//!     Ok(theta.to_f64())
//! }, config)?;
//!
//! println!("Convergence: R-hat = {:.3}", result.diagnostics.r_hat);
//! # Ok(())
//! # }
//! ```

pub mod metropolis_hastings;
pub mod traits;

/// Hamiltonian Monte Carlo (HMC) and related algorithms.
#[cfg(feature = "burn-backend")]
pub mod hmc;

// Re-export main types
pub use metropolis_hastings::MetropolisHastings;
pub use traits::{MCMCInitializer, MCMCKernel, MCMCSampler, SimpleState};
