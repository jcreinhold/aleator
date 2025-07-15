//! Model definition and inference framework.
//!
//! This module provides two complementary APIs for defining probabilistic models:
//!
//! 1. **Derive Macro** (via `aleator-derive`): Declarative model definition
//! 2. **Builder API**: Dynamic model construction
//!
//! # Derive Macro Example
//!
//! ```ignore
//! use aleator_derive::Model;
//! use aleator_core::types::{Probability, PositiveReal};
//!
//! #[derive(Model)]
//! struct LoadBalancer {
//!     #[param(prior = "beta(2.0, 2.0)")]
//!     server_preference: Probability,
//!     
//!     #[param(prior = "gamma(5.0, 0.1)")]
//!     mean_latency: PositiveReal,
//!     
//!     #[data]
//!     request_logs: Vec<RequestLog>,
//! }
//! ```
//!
//! # Builder API Example
//!
//! ```ignore
//! use aleator_core::model::ModelFactory;
//! use aleator_core::distributions::{exponential, gamma};
//!
//! let model = ModelFactory::builder()
//!     .param("failure_rate", exponential(0.01))
//!     .param("recovery_time", gamma(2.0, 0.1))
//!     .plate("servers", 10, |i| {
//!         param(format!("server_{}_uptime", i), gamma(100.0, 0.01))
//!     })
//!     .build()
//!     .unwrap();
//! ```

mod builder;
mod error;
mod inference;
mod types;

pub use builder::{CompiledModel, HasParams, ModelBuilder, ModelBuilderExt, ModelFactory, NeedsParams};
pub use error::ModelError;
pub use inference::{Posterior, SamplingConfig};
pub use types::{ModelParam, Plate, ProbabilisticModel};

// Re-export for convenience
pub use crate::distributions;
pub use crate::types::{PositiveReal, Probability};
