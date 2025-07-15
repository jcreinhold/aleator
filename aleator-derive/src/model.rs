//! Model derive macro implementation.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Fields};

use crate::codegen::{generate_builder_struct, generate_model_impl};
use crate::parse::{ModelField, parse_field_attrs};
use syn::spanned::Spanned;

/// Main entry point for Model derive macro
pub fn derive_model(input: DeriveInput) -> syn::Result<TokenStream> {
    // Only support structs with named fields
    let fields = match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => &fields.named,
            _ => {
                return Err(syn::Error::new_spanned(
                    &input,
                    "Model can only be derived for structs with named fields",
                ));
            }
        },
        _ => return Err(syn::Error::new_spanned(&input, "Model can only be derived for structs")),
    };

    // Parse field attributes
    let mut model_fields = Vec::new();
    let mut has_params = false;

    for field in fields {
        if let Some(attr) = parse_field_attrs(field)? {
            let name = field.ident.as_ref().unwrap().clone();
            let ty = field.ty.clone();
            let span = field.span();

            if matches!(attr, crate::parse::FieldAttr::Param { .. }) {
                has_params = true;
            }

            model_fields.push(ModelField { name, ty, attr, span });
        }
    }

    // Validate we have at least one parameter
    if !has_params {
        return Err(syn::Error::new_spanned(
            &input,
            "Model must have at least one #[param] field",
        ));
    }

    // Generate implementations
    let model_impl = generate_model_impl(&input, &model_fields)?;
    let builder_struct = generate_builder_struct(&input, &model_fields)?;

    // Generate Default implementation if all fields have defaults
    let default_impl = generate_default_impl(&input, &model_fields)?;

    Ok(quote! {
        #model_impl
        #builder_struct
        #default_impl
    })
}

/// Generate Default implementation for the model
fn generate_default_impl(input: &DeriveInput, fields: &[ModelField]) -> syn::Result<TokenStream> {
    let struct_name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    // Check if we can generate Default
    // Parameters get default values, data/observations must be Option or Vec
    let can_default = fields.iter().all(|f| {
        match &f.attr {
            crate::parse::FieldAttr::Param { .. } => true,
            crate::parse::FieldAttr::Data | crate::parse::FieldAttr::Observations => {
                // Check if type is Option or Vec
                if let syn::Type::Path(path) = &f.ty {
                    if let Some(segment) = path.path.segments.last() {
                        let ident = &segment.ident;
                        return ident == "Option" || ident == "Vec";
                    }
                }
                false
            }
            crate::parse::FieldAttr::Plate { .. } => true,
        }
    });

    if !can_default {
        return Ok(TokenStream::new());
    }

    // Generate field defaults
    let field_defaults = fields.iter().map(|f| {
        let name = &f.name;
        match &f.attr {
            crate::parse::FieldAttr::Param { .. } => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use syn::parse_quote;

    #[test]
    fn test_valid_model() {
        let input: DeriveInput = parse_quote! {
            #[derive(Model)]
            struct TestModel {
                #[param(prior = "gamma(2.0, 1.0)")]
                rate: PositiveReal,

                #[data]
                observations: Vec<f64>,
            }
        };

        let result = derive_model(input);
        assert!(result.is_ok());
    }

    #[test]
    fn test_no_params_error() {
        let input: DeriveInput = parse_quote! {
            #[derive(Model)]
            struct TestModel {
                #[data]
                observations: Vec<f64>,
            }
        };

        let result = derive_model(input);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("at least one #[param]"));
    }
}
