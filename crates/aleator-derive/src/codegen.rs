//! Code generation for Model derive macro.
//!
//! Generates minimal, working implementations for probabilistic models.

use proc_macro2::TokenStream;
use quote::quote;
use syn::DeriveInput;

use crate::parse::{FieldAttr, ModelField};

/// Parse distribution factory function call and add f64 suffixes to float literals
fn parse_distribution(dist_str: &str) -> TokenStream {
    // Extract distribution name and parameters
    if let Some(paren_idx) = dist_str.find('(') {
        let dist_name = &dist_str[..paren_idx];
        let params = &dist_str[paren_idx..];

        // Extract parameters without parentheses
        // Use saturating_sub to prevent underflow
        let end_idx = params.len().saturating_sub(1);
        let params_without_parens = if params.len() > 1 { &params[1..end_idx] } else { "" };

        // Split parameters and add f64 suffix to float literals
        let params_with_types = params_without_parens
            .split(',')
            .map(|param| {
                let trimmed = param.trim();
                // Check if it's a float literal (contains a dot and parses as f64)
                if trimmed.contains('.')
                    && trimmed.parse::<f64>().is_ok()
                    && !trimmed.ends_with("f32")
                    && !trimmed.ends_with("f64")
                {
                    format!("{trimmed}f64")
                } else {
                    trimmed.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");

        let new_call = format!("::aleator_distributions::{dist_name}({params_with_types})");

        new_call
            .parse()
            .unwrap_or_else(|_| quote! { compile_error!("Invalid distribution syntax") })
    } else {
        quote! { compile_error!("Distribution must include parameters") }
    }
}

/// Generate the Model implementation
pub fn generate_model_impl(input: &DeriveInput, fields: &[ModelField]) -> syn::Result<TokenStream> {
    let struct_name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    // Generate the sample method
    let sample_impl = generate_sample_method(fields);

    // Generate the log_prob method
    let log_prob_impl = generate_log_prob_method(fields);

    // Generate parameter info methods
    let param_info = generate_param_info(fields);

    // Generate a Default implementation if not already derived
    let default_impl = generate_default_impl(input, fields)?;

    Ok(quote! {
        impl #impl_generics #struct_name #ty_generics #where_clause {
            /// Sample from the prior distributions.
            ///
            /// # Arguments
            ///
            /// * `rng` - Random number generator
            pub fn sample(rng: &mut ::fastrand::Rng) -> Self {
                #sample_impl
            }

            /// Compute the total log probability.
            ///
            /// # Returns
            ///
            /// The sum of log probabilities for all parameters
            pub fn log_prob(&self) -> f64 {
                #log_prob_impl
            }

            #param_info
        }

        #default_impl
    })
}

/// Generate the sample method body
fn generate_sample_method(fields: &[ModelField]) -> TokenStream {
    let field_samples = fields.iter().map(|field| {
        let name = &field.name;
        match &field.attr {
            FieldAttr::Param { prior, .. } => {
                // Parse the prior distribution and generate sampling code
                let sample_expr = parse_distribution_sample(prior);
                quote! { #name: #sample_expr }
            }
            FieldAttr::Data => {
                // Data fields get default values
                quote! { #name: Default::default() }
            }
        }
    });

    quote! {
        Self {
            #(#field_samples),*
        }
    }
}

/// Generate the `log_prob` method body
fn generate_log_prob_method(fields: &[ModelField]) -> TokenStream {
    let log_prob_exprs = fields.iter().filter_map(|field| match &field.attr {
        FieldAttr::Param { prior, .. } => {
            let name = &field.name;
            let log_prob_expr = parse_distribution_log_prob(prior, name);
            Some(log_prob_expr)
        }
        FieldAttr::Data => None,
    });

    quote! {
        let mut total = 0.0f64;
        #(total += #log_prob_exprs;)*
        total
    }
}

/// Generate parameter information methods
fn generate_param_info(fields: &[ModelField]) -> TokenStream {
    let param_fields: Vec<_> = fields
        .iter()
        .filter(|f| matches!(f.attr, FieldAttr::Param { .. }))
        .collect();

    let param_names: Vec<String> = param_fields.iter().map(|f| f.name.to_string()).collect();
    let param_priors: Vec<&String> = param_fields
        .iter()
        .filter_map(|f| match &f.attr {
            FieldAttr::Param { prior, .. } => Some(prior),
            FieldAttr::Data => None,
        })
        .collect();

    quote! {
        /// Get the names of all parameters in this model.
        pub fn param_names() -> &'static [&'static str] {
            &[#(#param_names),*]
        }

        /// Get the prior specifications for all parameters.
        pub fn param_priors() -> ::fxhash::FxHashMap<&'static str, &'static str> {
            let mut priors = ::fxhash::FxHashMap::default();
            #(priors.insert(#param_names, #param_priors);)*
            priors
        }
    }
}

/// Parse a distribution string and generate sampling code
fn parse_distribution_sample(dist_str: &str) -> TokenStream {
    // Parse the distribution string
    let dist_call = parse_distribution(dist_str);
    quote! {
        {
            use ::aleator_distributions::Distribution;
            let dist = #dist_call;
            dist.sample(rng)
        }
    }
}

/// Parse a distribution string and generate `log_prob` code
fn parse_distribution_log_prob(dist_str: &str, field_name: &syn::Ident) -> TokenStream {
    let dist_call = parse_distribution(dist_str);
    quote! {
        {
            use ::aleator_distributions::Distribution;
            let dist = #dist_call;
            dist.log_prob(self.#field_name)
        }
    }
}

/// Generate Default implementation for the model
fn generate_default_impl(input: &DeriveInput, fields: &[ModelField]) -> syn::Result<TokenStream> {
    let struct_name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    // Check if Default is already derived
    let has_default = input.attrs.iter().any(|attr| {
        if attr.path().is_ident("derive") {
            // Simple string check for Default in derive attribute
            if let Ok(tokens) = attr.meta.require_list() {
                return tokens.tokens.to_string().contains("Default");
            }
        }
        false
    });

    if has_default {
        return Ok(TokenStream::new());
    }

    // Generate field defaults
    let field_defaults = fields.iter().map(|f| {
        let name = &f.name;
        quote! { #name: Default::default() }
    });

    Ok(quote! {
        impl #impl_generics Default for #struct_name #ty_generics #where_clause {
            fn default() -> Self {
                Self {
                    #(#field_defaults),*
                }
            }
        }
    })
}
