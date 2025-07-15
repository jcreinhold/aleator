//! Procedural macros for Aleator probabilistic programming.
//!
//! This crate provides derive macros and attribute macros to make
//! probabilistic programming more ergonomic in Rust.
//!
//! Currently a placeholder for future macro development.

use proc_macro::TokenStream;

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
