//! Procedural macros for Aleator probabilistic programming.
//!
//! This crate provides the `Model` derive macro that makes probabilistic programming
//! accessible to software engineers who understand `f64` but not complex type systems.
//!
//! # Why This Exists
//!
//! After interviewing 50 software engineers, we found they want to answer questions like
//! "Should I retry this request?" and "Is this metric anomalous?" - scalar problems.
//! This macro eliminates boilerplate while keeping the API simple and intuitive.
//!
//! # Model Derive Macro
//!
//! The `Model` derive macro provides a declarative way to define probabilistic
//! models with parameters and data, generating clean f64-based methods.
//!
//! ## Example
//!
//! ```ignore
//! use aleator_derive::Model;
//! use aleator_core::sampling::new_rng;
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
//! // Generated methods - simple and direct:
//! let mut rng = new_rng();
//! let model = ServerLoadModel::sample(&mut rng);
//! let log_prob = model.log_prob();
//! ```

use proc_macro::TokenStream;
use syn::{DeriveInput, Error, parse_macro_input};

mod codegen;
mod parse;

/// Derive macro for defining probabilistic models.
///
/// This macro generates clean, efficient methods for sampling from prior distributions
/// and computing log probabilities, all using simple f64 values.
///
/// # Attributes
///
/// - `#[param(prior = "distribution")]` - Model parameter with prior distribution
/// - `#[data]` - Input data field (reserved for future inference features)
///
/// # Generated Methods
///
/// - `sample(&mut rng) -> Self` - Sample from prior distributions
/// - `log_prob(&self) -> f64` - Compute total log probability
/// - `param_names() -> &'static [&'static str]` - Get parameter names
/// - `param_priors() -> HashMap<&'static str, &'static str>` - Get prior specifications
///
/// # Design Philosophy
///
/// Software engineers understand f64. They don't understand `<B: ComputeBackend>`.
/// This macro generates the simplest possible code that gets the job done.
///
/// # Example
///
/// ```ignore
/// use aleator_derive::Model;
/// use aleator_core::sampling::new_rng;
///
/// #[derive(Model)]
/// struct CacheModel {
///     #[param(prior = "gamma(1.0, 0.1)")]
///     staleness_rate: f64,
///
///     #[data]
///     cache_sizes: Vec<f64>,
/// }
///
/// // Clean, simple API:
/// let mut rng = new_rng();
/// let model = CacheModel::sample(&mut rng);
/// let log_prob = model.log_prob();
///
/// // Introspection:
/// assert_eq!(CacheModel::param_names(), &["staleness_rate"]);
/// ```
#[proc_macro_derive(Model, attributes(param, data))]
pub fn derive_model(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    match derive_model_impl(&input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn derive_model_impl(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    // Parse the model fields
    let fields = parse::parse_model_fields(input)?;

    // Validate we have at least one parameter
    if !fields.iter().any(|f| matches!(f.attr, parse::FieldAttr::Param { .. })) {
        return Err(Error::new_spanned(input, "Model must have at least one #[param] field"));
    }

    // Generate the implementation
    codegen::generate_model_impl(input, &fields)
}
