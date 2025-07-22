//! Code generation for Model derive macro.
//!
//! Generates minimal, working implementations for probabilistic models.

use proc_macro2::TokenStream;
use quote::quote;
use syn::DeriveInput;

use crate::parse::{FieldAttr, ModelField};

/// Add backend parameter to distribution factory function call
fn add_backend_to_distribution(dist_str: &str) -> TokenStream {
    // Extract distribution name and parameters
    if let Some(paren_idx) = dist_str.find('(') {
        let dist_name = &dist_str[..paren_idx];
        let params = &dist_str[paren_idx..];

        // Insert backend as first parameter
        let params_without_parens = &params[1..params.len() - 1];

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

        let new_call = format!("::aleator_core::{dist_name}(backend, {params_with_types})");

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
            /// * `backend` - The computation backend to use for tensor operations
            /// * `rng` - Random number generator
            pub fn sample<B, R>(backend: &B, rng: &mut R) -> Self
            where
                B: ::aleator_core::backend::ComputeBackend + Clone,
                B::Scalar: ::std::convert::From<f64> + ::aleator_core::backend::float_type::AleatorFloat,
                R: ::rand::Rng,
            {
                #sample_impl
            }

            /// Compute the total log probability.
            ///
            /// # Arguments
            ///
            /// * `backend` - The computation backend to use for tensor operations
            ///
            /// # Returns
            ///
            /// The sum of log probabilities for all parameters
            pub fn log_prob<B>(&self, backend: &B) -> B::Scalar
            where
                B: ::aleator_core::backend::ComputeBackend + Clone,
                B::Scalar: ::std::convert::From<f64> + ::aleator_core::backend::float_type::AleatorFloat,
            {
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
        use ::aleator_core::backend::float_type::AleatorFloat;
        use ::std::ops::AddAssign;
        let mut total = B::Scalar::zero();
        #(total.add_assign(#log_prob_exprs);)*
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
        pub fn param_priors() -> ::std::collections::HashMap<&'static str, &'static str> {
            let mut priors = ::std::collections::HashMap::new();
            #(priors.insert(#param_names, #param_priors);)*
            priors
        }
    }
}

/// Parse a distribution string and generate sampling code
fn parse_distribution_sample(dist_str: &str) -> TokenStream {
    // Parse the distribution string to add backend parameter
    let dist_with_backend = add_backend_to_distribution(dist_str);
    quote! {
        {
            use ::aleator_core::Distribution;
            use ::aleator_core::backend::TensorOps;
            use ::aleator_core::backend::float_type::AleatorFloat;
            let dist = #dist_with_backend;
            B::Scalar::to_f64(dist.sample(rng).as_scalar())
        }
    }
}

/// Parse a distribution string and generate `log_prob` code
fn parse_distribution_log_prob(dist_str: &str, field_name: &syn::Ident) -> TokenStream {
    let dist_with_backend = add_backend_to_distribution(dist_str);
    quote! {
        {
            use ::aleator_core::Distribution;
            use ::aleator_core::backend::TensorOps;
            use ::aleator_core::backend::float_type::AleatorFloat;
            let dist = #dist_with_backend;
            let value_tensor = backend.scalar(B::Scalar::from_f64(self.#field_name));
            dist.log_prob(&value_tensor).as_scalar()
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
