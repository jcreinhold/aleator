//! Simplified code generation for Model derive macro.
//!
//! This version focuses on generating compilable code that works with the current API.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::DeriveInput;

use crate::parse::{FieldAttr, ModelField};

/// Generate the Model implementation
pub fn generate_model_impl_v2(input: &DeriveInput, fields: &[ModelField]) -> syn::Result<TokenStream> {
    let struct_name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    // Separate fields by type
    let param_fields: Vec<_> = fields
        .iter()
        .filter(|f| matches!(f.attr, FieldAttr::Param { .. }))
        .collect();

    let _data_fields: Vec<_> = fields.iter().filter(|f| matches!(f.attr, FieldAttr::Data)).collect();

    // Generate a simple builder method that returns the struct itself
    let builder_name = format_ident!("{}Builder", struct_name);

    // Generate parameter names list
    let param_names: Vec<String> = param_fields.iter().map(|f| f.name.to_string()).collect();

    Ok(quote! {
        impl #impl_generics #struct_name #ty_generics #where_clause {
            /// Get the names of all parameters in this model.
            pub fn param_names() -> &'static [&'static str] {
                &[#(#param_names),*]
            }

            /// Create a new builder (returns self for now).
            pub fn builder() -> #builder_name {
                #builder_name::new()
            }
        }

        // Implement ProbabilisticModel trait
        impl #impl_generics ::aleator_core::model::ProbabilisticModel for #struct_name #ty_generics #where_clause {
            type Params = ::std::collections::HashMap<String, f64>;

            fn validate(&self) -> Result<(), ::aleator_core::model::ModelError> {
                Ok(())
            }
        }

        // Generate a simple builder struct
        pub struct #builder_name;

        impl #builder_name {
            pub fn new() -> Self {
                Self
            }

            pub fn with_config(self, _config: ::aleator_core::model::SamplingConfig) -> Self {
                self
            }
        }

        impl Default for #builder_name {
            fn default() -> Self {
                Self::new()
            }
        }
    })
}

/// Generate Default implementation for the model (only if all fields can have defaults)
pub fn generate_default_impl_v2(input: &DeriveInput, fields: &[ModelField]) -> syn::Result<TokenStream> {
    let struct_name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    // Don't generate Default if the struct already has it
    for attr in &input.attrs {
        if attr.path().is_ident("derive") {
            let nested =
                attr.parse_args_with(syn::punctuated::Punctuated::<syn::Path, syn::Token![,]>::parse_terminated)?;
            for path in nested {
                if path.is_ident("Default") {
                    return Ok(TokenStream::new());
                }
            }
        }
    }

    // Generate field defaults for parameters with type-specific defaults
    let field_defaults = fields.iter().map(|f| {
        let name = &f.name;
        match &f.attr {
            FieldAttr::Param { .. } => {
                // Parameters get default values based on type
                if let syn::Type::Path(path) = &f.ty {
                    if let Some(segment) = path.path.segments.last() {
                        let type_name = segment.ident.to_string();
                        match type_name.as_str() {
                            "Probability" => quote! {
                                #name: ::aleator_core::types::Probability::from_f64(0.5).unwrap()
                            },
                            "PositiveReal" => quote! {
                                #name: ::aleator_core::types::PositiveReal::from_f64(1.0).unwrap()
                            },
                            _ => quote! { #name: Default::default() },
                        }
                    } else {
                        quote! { #name: Default::default() }
                    }
                } else {
                    quote! { #name: Default::default() }
                }
            }
            _ => quote! { #name: Default::default() },
        }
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
