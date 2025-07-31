//! Sequential Monte Carlo (Particle Filtering) for Aleator
//!
//! This module implements high-performance Sequential Monte Carlo algorithms
//! optimized for Aleator's architecture. SMC excels at:
//! - Online/streaming inference
//! - Non-Markovian models
//! - Model evidence computation
//! - Rare event simulation
//!
//! # Example
//!
//! ```rust,ignore
//! use aleator::inference::smc::{SMC, SMCConfig};
//! use aleator::context::Context;
//! use aleator_core::distributions::normal;
//!
//! // Define a simple state-space model
//! fn model(ctx: &mut Context, observation: f64) -> Result<f64, ContextError> {
//!     // Hidden state evolution
//!     let state = if ctx.iteration() == 0 {
//!         ctx.sample(auto(), &normal(0.0, 1.0))?
//!     } else {
//!         let prev = ctx.get_previous_value()?;
//!         ctx.sample(auto(), &normal(prev, 0.1))?
//!     };
//!     
//!     // Observation model
//!     ctx.observe(auto(), &normal(state, 0.5), observation)?;
//!     
//!     Ok(state)
//! }
//!
//! // Run SMC
//! let observations = vec![0.5, 0.8, 1.2, 1.0];
//! let config = SMCConfig::default().particles(1000);
//! let smc = SMC::new();
//! let result = smc.run(model, &observations, config)?;
//!
//! println!("Final state estimate: {:.2}", result.mean());
//! println!("Log marginal likelihood: {:.2}", result.log_marginal_likelihood);
//! ```

pub mod algorithm;
pub mod config;
pub mod context;
pub mod particle;
pub mod resampling;
pub mod result;
pub mod weights;

// Re-export main types
pub use algorithm::{SMC, StreamingSMC};
pub use config::{ResamplingMethod, SMCConfig};
pub use context::SMCContext;
pub use particle::{Particle, ParticleMut, ParticleSet};
pub use resampling::{
    AncestorTracker, MultinomialResampling, ResamplingStrategy, ResidualResampling, StratifiedResampling,
    SystematicResampling,
};
pub use result::{SMCResult, SMCStep};
pub use weights::{effective_sample_size, normalize_log_weights, should_resample};
