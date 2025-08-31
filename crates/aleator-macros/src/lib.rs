//! Procedural macros for Aleator probabilistic programming.
//!
//! The `#[model]` macro transforms sampling statements to preserve
//! parameter names, enabling natural result access.

use proc_macro::TokenStream;
use quote::quote;
use syn::{ItemFn, parse_macro_input};

mod transform;
use transform::ModelTransformer;

/// Transforms a function to preserve parameter names.
///
/// This macro rewrites sampling statements to inject parameter names,
/// enabling natural access to results by name rather than position.
///
/// # Example
/// ```ignore
/// use aleator_macros::model;
///
/// #[model]
/// fn my_model(ctx: &mut dyn Context) -> Result<(), ContextError> {
///     let mu = ctx.sample(&normal(0.0, 1.0))?;
///     // Transforms to: ctx.sample_named("mu", &normal(0.0, 1.0))?
/// }
/// ```
///
/// # Handling Unused Variables
///
/// If parameters are sampled but not used in the model, Rust will emit
/// unused variable warnings. You can handle this in several ways:
///
/// ```ignore
/// #[model]
/// fn my_model(ctx: &mut dyn Context) -> Result<(), ContextError> {
///     // Option 1: Use underscore prefix (parameter still accessible as "_theta" in results)
///     let _theta = ctx.sample(&normal(0.0, 1.0))?;
///     
///     // Option 2: Add allow attribute
///     #[allow(unused_variables)]
///     let beta = ctx.sample(&normal(0.0, 1.0))?;
///     
///     // Option 3: Use the variable somehow
///     let gamma = ctx.sample(&normal(0.0, 1.0))?;
///     let _ = gamma; // Explicitly mark as used
///     
///     Ok(())
/// }
/// ```
#[proc_macro_attribute]
pub fn model(_args: TokenStream, input: TokenStream) -> TokenStream {
    let func = parse_macro_input!(input as ItemFn);

    let transformed = ModelTransformer::transform(func);

    TokenStream::from(quote! { #transformed })
}
