//! Procedural macros for Aleator probabilistic programming.
//!
//! This crate provides derive macros and attribute macros to make
//! probabilistic programming more ergonomic in Rust.
//!
//! # Model Derive Macro
//!
//! The `Model` derive macro provides a declarative way to define probabilistic
//! models with parameters, data, and observations.
//!
//! ## Example
//!
//! ```ignore
//! use aleator_derive::Model;
//! use aleator_core::types::{Probability, PositiveReal};
//!
//! #[derive(Model)]
//! struct RaceConditionDetector {
//!     #[param(prior = "beta(1.0, 10.0)")]  // Prior: races are rare
//!     race_probability: Probability,
//!
//!     #[param(prior = "gamma(2.0, 0.01)")]  // Mean ~200ms
//!     lock_hold_time: PositiveReal,
//!
//!     #[data]
//!     observed_delays: Vec<f64>,
//!
//!     #[observations]
//!     detected_races: usize,
//! }
//!
//! // Generated methods:
//! let posterior = RaceConditionDetector::infer(
//!     vec![150.0, 200.0, 180.0],  // observed delays
//!     2,                          // detected races
//! ).unwrap();
//! ```

use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

mod codegen;
mod codegen_v2;
mod model;
mod parse;

/// Derive macro for defining probabilistic models.
///
/// This macro generates methods for inference, sampling, and model building
/// based on field attributes.
///
/// # Attributes
///
/// - `#[param(prior = "distribution")]` - Model parameter with prior distribution
/// - `#[data]` - Input data field
/// - `#[observations]` - Observed outcomes
/// - `#[plate("name", size)]` - Plate notation for repeated sampling
///
/// # Generated Methods
///
/// - `builder()` - Create a model builder
/// - `infer(...)` - Perform inference with data/observations
/// - `with_config(config)` - Use custom sampling configuration
///
/// # Example
///
/// ```ignore
/// #[derive(Model)]
/// struct CacheModel {
///     #[param(prior = "exponential(0.1)")]
///     staleness_rate: PositiveReal,
///     
///     #[data]
///     cache_entries: Vec<Entry>,
/// }
/// ```
#[proc_macro_derive(Model, attributes(param, data, observations, plate))]
pub fn derive_model(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    match model::derive_model(&input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Function-like procedural macro for dynamic model construction.
///
/// This macro provides a concise syntax for building models dynamically
/// when the derive macro's constraints don't apply.
///
/// # Example
///
/// ```ignore
/// let model = model! {
///     params {
///         failure_rate ~ exponential(0.01);
///         recovery_time ~ gamma(2.0, 0.1);
///         correlation ~ uniform(-1.0, 1.0) where |x| x.abs() < 0.95;
///     }
///     
///     data {
///         events: Vec<Event> = load_events();
///     }
///     
///     plate servers(10) {
///         uptime[i] ~ gamma(100.0, 0.01);
///     }
///     
///     observe {
///         total_failures ~ poisson(failure_rate * events.len());
///     }
/// };
/// ```
#[proc_macro]
pub fn model(input: TokenStream) -> TokenStream {
    let input = proc_macro2::TokenStream::from(input);

    match model::parse_model_dsl(input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Placeholder derive macro for future distribution implementations.
///
/// # Future Usage
/// ```ignore
/// #[derive(Distribution)]
/// struct MyDistribution {
///     mean: f64,
///     variance: f64,
/// }
/// ```
#[proc_macro_derive(Distribution)]
pub fn derive_distribution(_input: TokenStream) -> TokenStream {
    TokenStream::new()
}
