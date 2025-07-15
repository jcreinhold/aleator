//! Code generation for Model derive macro.
//!
//! Generates minimal, working implementations for probabilistic models.

use proc_macro2::TokenStream;
use quote::quote;
use syn::DeriveInput;

use crate::parse::{FieldAttr, ModelField};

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
            pub fn sample<R: ::rand::Rng>(rng: &mut R) -> Self {
                #sample_impl
            }
            
            /// Compute the total log probability.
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

/// Generate the log_prob method body
fn generate_log_prob_method(fields: &[ModelField]) -> TokenStream {
    let log_prob_exprs = fields.iter().filter_map(|field| {
        match &field.attr {
            FieldAttr::Param { prior, .. } => {
                let name = &field.name;
                let log_prob_expr = parse_distribution_log_prob(prior, name);
                Some(log_prob_expr)
            }
            _ => None,
        }
    });
    
    quote! {
        let mut total = 0.0;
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
            _ => None,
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
    // For now, just pass through to aleator_core factory functions
    let dist_expr: TokenStream = dist_str.parse().unwrap_or_else(|_| quote! { compile_error!("Invalid distribution syntax") });
    quote! { 
        {
            use ::aleator_core::Distribution;
            ::aleator_core::distributions::#dist_expr.sample(rng)
        }
    }
}

/// Parse a distribution string and generate log_prob code
fn parse_distribution_log_prob(dist_str: &str, field_name: &syn::Ident) -> TokenStream {
    let dist_expr: TokenStream = dist_str.parse().unwrap_or_else(|_| quote! { compile_error!("Invalid distribution syntax") });
    quote! { 
        {
            use ::aleator_core::Distribution;
            ::aleator_core::distributions::#dist_expr.log_prob(self.#field_name)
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
