//! Model derive macro implementation.

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::{Data, DeriveInput, Expr, Fields, Ident, Token, Type, parse::Parse, parse::ParseStream};

use crate::codegen_v2::{generate_default_impl_v2, generate_model_impl_v2};
use crate::parse::{ModelField, parse_field_attrs};
use syn::spanned::Spanned;

/// Main entry point for Model derive macro
pub fn derive_model(input: &DeriveInput) -> syn::Result<TokenStream> {
    // Only support structs with named fields
    let fields = match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => &fields.named,
            _ => {
                return Err(syn::Error::new_spanned(
                    input,
                    "Model can only be derived for structs with named fields",
                ));
            }
        },
        _ => return Err(syn::Error::new_spanned(input, "Model can only be derived for structs")),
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
            input,
            "Model must have at least one #[param] field",
        ));
    }

    // Generate implementations using simplified v2 codegen
    let model_impl = generate_model_impl_v2(input, &model_fields)?;
    let default_impl = generate_default_impl_v2(input, &model_fields)?;

    Ok(quote! {
        #model_impl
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
            crate::parse::FieldAttr::Param { .. } | crate::parse::FieldAttr::Plate { .. } => true,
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

// DSL parser for function-like macro

/// DSL for model construction
struct ModelDsl {
    params: Vec<ParamDef>,
    data: Vec<DataDef>,
    plates: Vec<PlateDef>,
    #[allow(dead_code)] // Will be used in future DSL expansion
    observations: Vec<ObserveDef>,
}

struct ParamDef {
    name: Ident,
    distribution: Expr,
    constraint: Option<Expr>,
}

struct DataDef {
    name: Ident,
    #[allow(dead_code)] // Type information will be used for validation
    ty: Type,
    init: Expr,
}

struct PlateDef {
    name: Ident,
    size: Expr,
    params: Vec<ParamDef>,
}

struct ObserveDef {
    #[allow(dead_code)] // Will be used in observation DSL
    name: Ident,
    #[allow(dead_code)] // Will be used in observation DSL
    distribution: Expr,
}

impl Parse for ModelDsl {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut params = Vec::new();
        let mut data = Vec::new();
        let mut plates = Vec::new();
        let mut observations = Vec::new();

        while !input.is_empty() {
            let section: Ident = input.parse()?;

            match section.to_string().as_str() {
                "params" => {
                    let content;
                    syn::braced!(content in input);
                    while !content.is_empty() {
                        params.push(content.parse()?);
                        if !content.is_empty() {
                            content.parse::<Token![;]>()?;
                        }
                    }
                }
                "data" => {
                    let content;
                    syn::braced!(content in input);
                    while !content.is_empty() {
                        data.push(content.parse()?);
                        if !content.is_empty() {
                            content.parse::<Token![;]>()?;
                        }
                    }
                }
                "plate" => {
                    plates.push(input.parse()?);
                }
                "observe" => {
                    let content;
                    syn::braced!(content in input);
                    while !content.is_empty() {
                        observations.push(content.parse()?);
                        if !content.is_empty() {
                            content.parse::<Token![;]>()?;
                        }
                    }
                }
                _ => {
                    return Err(syn::Error::new(
                        section.span(),
                        format!("Unknown section '{section}'. Expected: params, data, plate, observe"),
                    ));
                }
            }
        }

        Ok(Self {
            params,
            data,
            plates,
            observations,
        })
    }
}

impl Parse for ParamDef {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![~]>()?;
        let distribution: Expr = input.parse()?;

        let constraint = if input.peek(Token![where]) {
            input.parse::<Token![where]>()?;
            Some(input.parse()?)
        } else {
            None
        };

        Ok(Self {
            name,
            distribution,
            constraint,
        })
    }
}

impl Parse for DataDef {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![:]>()?;
        let ty: Type = input.parse()?;
        input.parse::<Token![=]>()?;
        let init: Expr = input.parse()?;

        Ok(Self { name, ty, init })
    }
}

impl Parse for PlateDef {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let name: Ident = input.parse()?;

        let size_content;
        syn::parenthesized!(size_content in input);
        let size: Expr = size_content.parse()?;

        let content;
        syn::braced!(content in input);

        let mut params = Vec::new();
        while !content.is_empty() {
            params.push(content.parse()?);
            if !content.is_empty() {
                content.parse::<Token![;]>()?;
            }
        }

        Ok(Self { name, size, params })
    }
}

impl Parse for ObserveDef {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let name: Ident = input.parse()?;
        input.parse::<Token![~]>()?;
        let distribution: Expr = input.parse()?;

        Ok(Self { name, distribution })
    }
}

/// Parse the model DSL and generate builder code
pub fn parse_model_dsl(input: TokenStream) -> syn::Result<TokenStream> {
    let dsl: ModelDsl = syn::parse2(input)?;

    if dsl.params.is_empty() {
        return Err(syn::Error::new(
            Span::call_site(),
            "Model must have at least one parameter",
        ));
    }

    // Generate builder chain
    let mut builder_chain = quote! {
        ::aleator_core::model::ModelFactory::builder()
    };

    // Add parameters
    for param in &dsl.params {
        let name = &param.name;
        let name_str = name.to_string();
        let dist = &param.distribution;

        builder_chain = if let Some(_constraint) = &param.constraint {
            quote! {
                #builder_chain
                    .param(#name_str, {
                        let dist = #dist;
                        // TODO: Add validation wrapper
                        dist
                    })
            }
        } else {
            quote! {
                #builder_chain.param(#name_str, #dist)
            }
        };
    }

    // Add data
    for data_def in &dsl.data {
        let name_str = data_def.name.to_string();
        let init = &data_def.init;
        builder_chain = quote! {
            #builder_chain.data(#name_str, #init)
        };
    }

    // Add plates
    for plate in &dsl.plates {
        let plate_name = plate.name.to_string();
        let size = &plate.size;

        // Generate plate builder lambda
        let plate_params = plate.params.iter().map(|p| {
            let name_str = format!("{}", p.name);
            let dist = &p.distribution;
            quote! {
                p.param(#name_str.to_string(), #dist)
            }
        });

        builder_chain = quote! {
            #builder_chain.plate(#plate_name, #size, |mut p| {
                #(#plate_params).*
            })
        };
    }

    // Build the model
    Ok(quote! {
        #builder_chain.build()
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

        let result = derive_model(&input);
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

        let result = derive_model(&input);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("at least one #[param]"));
    }
}
