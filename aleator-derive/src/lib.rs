//! Procedural macros for Aleator probabilistic programming.
//!
//! This crate provides derive macros to make probabilistic programming
//! more accessible to everyday software engineers.
//!
//! # Model Derive Macro
//!
//! The `Model` derive macro provides a declarative way to define probabilistic
//! models with parameters and data.
//!
//! ## Example
//!
//! ```ignore
//! use aleator_derive::Model;
//! use aleator_core::{normal, uniform};
//!
//! #[derive(Model)]
//! struct ServerLoadModel {
//!     #[param(prior = "normal(50.0, 10.0)")]
//!     baseline_cpu: f64,
//!
//!     #[param(prior = "uniform(0.0, 30.0)")]
//!     spike_amplitude: f64,
//!     
//!     #[data]
//!     server_metrics: Vec<f64>,
//! }
//!
//! // Generated methods:
//! let model = ServerLoadModel::sample(&mut rng);
//! let log_prob = model.log_prob();
//! ```

use proc_macro::TokenStream;
use syn::{parse_macro_input, DeriveInput, Error};

mod codegen;
mod parse;

/// Derive macro for defining probabilistic models.
///
/// This macro generates methods for sampling from prior distributions
/// and computing log probabilities.
///
/// # Attributes
///
/// - `#[param(prior = "distribution")]` - Model parameter with prior distribution
/// - `#[data]` - Input data field (for future use)
///
/// # Generated Methods
///
/// - `sample(rng)` - Sample from prior distributions
/// - `log_prob()` - Compute total log probability
/// - `param_names()` - Get parameter names
///
/// # Example
///
/// ```ignore
/// #[derive(Model)]
/// struct CacheModel {
///     #[param(prior = "exponential(0.1)")]
///     staleness_rate: f64,
///     
///     #[data]
///     cache_sizes: Vec<f64>,
/// }
/// ```
#[proc_macro_derive(Model, attributes(param, data))]
pub fn derive_model(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    
    match derive_model_impl(input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn derive_model_impl(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    // Parse the model fields
    let fields = parse::parse_model_fields(&input)?;
    
    // Validate we have at least one parameter
    if !fields.iter().any(|f| matches!(f.attr, parse::FieldAttr::Param { .. })) {
        return Err(Error::new_spanned(
            &input,
            "Model must have at least one #[param] field",
        ));
    }
    
    // Generate the implementation
    codegen::generate_model_impl(&input, &fields)
}
