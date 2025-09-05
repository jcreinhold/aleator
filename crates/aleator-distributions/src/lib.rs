//! Probability distributions for Aleator probabilistic programming.
//!
//! This crate provides implementations of common probability distributions
//! along with sampling utilities and RNG management.
//!
//! # Architecture
//!
//! - **continuous**: Continuous distributions (Normal, Beta, Gamma, etc.)
//! - **discrete**: Discrete distributions (Bernoulli, Categorical, Poisson, etc.)
//! - **sampling**: RNG utilities and sampling infrastructure
//! - **factory**: Convenient factory functions for creating distributions
//!
//! # Usage
//!
//! ```ignore
//! use aleator_distributions::{normal, beta, bernoulli, Distribution};
//!
//! let mut rng = fastrand::Rng::new();
//! let norm = normal(0.0, 1.0);
//! let sample = norm.sample(&mut rng);
//! let log_p = norm.log_prob(0.5);
//! ```

pub mod continuous;
pub mod discrete;
pub mod sampling;

// Re-export all distributions
pub use continuous::*;
pub use discrete::*;

// Core traits and types
mod error;
mod info;
mod params;
mod traits;

pub use error::DistributionError;
pub use info::{DistributionInfo, type_ids};
pub use params::DistributionParams;
pub use traits::{DiscreteDistribution, Distribution};

// Factory functions module
mod factory;
pub use factory::*;

/// Internal test utilities module
///
/// This module is intended for internal testing only and should not be used
/// by external consumers of this crate.
#[doc(hidden)]
pub mod test_utils;
