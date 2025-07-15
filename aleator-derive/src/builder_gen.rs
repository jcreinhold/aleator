//! Builder pattern code generation for models.
//!
//! This module generates ergonomic builder APIs for probabilistic models
//! following Rust builder pattern best practices.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{DeriveInput, Ident, Type};

use crate::attributes::{ModelAttributes, DataAttribute, ObservationAttribute};

/// Generates a complete builder implementation for a model.
pub struct BuilderGenerator<'a> {
    model_name: &'a Ident,
    attrs: &'a ModelAttributes,
    generics: &'a syn::Generics,
}

impl<'a> BuilderGenerator<'a> {
    pub fn new(input: &'a DeriveInput, attrs: &'a ModelAttributes) -> Self {
        Self {
            model_name: &input.ident,
            attrs,
            generics: &input.generics,
        }
    }
    
    /// Generate the complete builder struct and implementation.
    pub fn generate(&self) -> TokenStream {
        let builder_struct = self.gen_builder_struct();
        let builder_impl = self.gen_builder_impl();
        let builder_methods = self.gen_builder_methods();
        
        quote! {
            #builder_struct
            #builder_impl
            #builder_methods
        }
    }
    
    /// Generate the builder struct definition.
    fn gen_builder_struct(&self) -> TokenStream {
        let builder_name = format_ident!("{}Builder", self.model_name);
        let (_, ty_generics, where_clause) = self.generics.split_for_impl();
        
        // Generate Option fields for data and observations
        let optional_fields = self.gen_optional_fields();
        
        quote! {
            /// Builder for [`#model_name`].
            pub struct #builder_name #ty_generics #where_clause {
                _phantom: ::std::marker::PhantomData<fn() -> #model_name #ty_generics>,
                #optional_fields
            }
        }
    }
    
    /// Generate Option<T> fields for the builder.
    fn gen_optional_fields(&self) -> TokenStream {
        let data_fields = self.attrs.data.iter().map(|d| {
            let name = &d.field_name;
            let ty = &d.field_type;
            quote! { #name: Option<#ty> }
        });
        
        let obs_fields = self.attrs.observations.iter().map(|o| {
            let name = &o.field_name;
            let ty = &o.field_type;
            quote! { #name: Option<#ty> }
        });
        
        quote! {
            #(#data_fields,)*
            #(#obs_fields,)*
        }
    }
    
    /// Generate the builder implementation.
    fn gen_builder_impl(&self) -> TokenStream {
        let builder_name = format_ident!("{}Builder", self.model_name);
        let (impl_generics, ty_generics, where_clause) = self.generics.split_for_impl();
        
        let new_method = self.gen_new_method();
        let setter_methods = self.gen_setter_methods();
        let build_method = self.gen_build_method();
        
        quote! {
            impl #impl_generics #builder_name #ty_generics #where_clause {
                #new_method
                #setter_methods
                #build_method
            }
        }
    }
    
    /// Generate the `new()` method for the builder.
    fn gen_new_method(&self) -> TokenStream {
        let field_inits = self.attrs.data.iter()
            .chain(self.attrs.observations.iter().map(|o| &o.field_name))
            .map(|_| quote! { None });
        
        quote! {
            /// Create a new builder instance.
            pub fn new() -> Self {
                Self {
                    _phantom: ::std::marker::PhantomData,
                    #(#field_inits,)*
                }
            }
        }
    }
    
    /// Generate setter methods for the builder.
    fn gen_setter_methods(&self) -> TokenStream {
        let data_setters = self.attrs.data.iter().map(|d| {
            let name = &d.field_name;
            let ty = &d.field_type;
            let doc = format!("Set the {} data.", name);
            
            quote! {
                #[doc = #doc]
                pub fn #name(mut self, value: #ty) -> Self {
                    self.#name = Some(value);
                    self
                }
            }
        });
        
        let obs_setters = self.attrs.observations.iter().map(|o| {
            let name = &o.field_name;
            let ty = &o.field_type;
            let doc = format!("Set the {} observations.", name);
            
            quote! {
                #[doc = #doc]
                pub fn #name(mut self, value: #ty) -> Self {
                    self.#name = Some(value);
                    self
                }
            }
        });
        
        quote! {
            #(#data_setters)*
            #(#obs_setters)*
        }
    }
    
    /// Generate the `build()` method that creates the model.
    fn gen_build_method(&self) -> TokenStream {
        let model_name = &self.model_name;
        let (_, ty_generics, _) = self.generics.split_for_impl();
        
        // Generate field extraction with error handling
        let field_extractions = self.gen_field_extractions();
        
        // Generate parameter defaults
        let param_defaults = self.gen_param_defaults();
        
        // Generate field assignments
        let field_assigns = self.gen_field_assignments();
        
        quote! {
            /// Build the model instance.
            /// 
            /// # Errors
            /// 
            /// Returns an error if required fields are missing.
            pub fn build(self) -> ::std::result::Result<#model_name #ty_generics, ::aleator_core::model::ModelError> {
                #field_extractions
                
                Ok(#model_name {
                    #param_defaults
                    #field_assigns
                })
            }
        }
    }
    
    /// Generate code to extract optional fields with error handling.
    fn gen_field_extractions(&self) -> TokenStream {
        let extractions = self.attrs.data.iter()
            .chain(self.attrs.observations.iter().map(|o| &o.field_name))
            .map(|field| {
                let name = match field {
                    d @ DataAttribute { .. } => &d.field_name,
                    _ => unreachable!(),
                };
                let name_str = name.to_string();
                
                quote! {
                    let #name = self.#name
                        .ok_or_else(|| ::aleator_core::model::ModelError::MissingField(#name_str.to_string()))?;
                }
            });
        
        quote! { #(#extractions)* }
    }
    
    /// Generate default values for parameters.
    fn gen_param_defaults(&self) -> TokenStream {
        self.attrs.params.iter().map(|p| {
            let name = &p.field_name;
            let default = match extract_base_type(&p.field_type) {
                Some("Probability") => quote! {
                    #name: ::aleator_core::types::Probability::from_f64(0.5)
                        .expect("Valid default probability"),
                },
                Some("PositiveReal") => quote! {
                    #name: ::aleator_core::types::PositiveReal::from_f64(1.0)
                        .expect("Valid default positive real"),
                },
                _ => quote! { #name: Default::default(), },
            };
            default
        }).collect()
    }
    
    /// Generate field assignments for the model construction.
    fn gen_field_assignments(&self) -> TokenStream {
        let assignments = self.attrs.data.iter()
            .chain(self.attrs.observations.iter().map(|o| &o.field_name))
            .map(|field| {
                let name = match field {
                    d @ DataAttribute { .. } => &d.field_name,
                    _ => unreachable!(),
                };
                quote! { #name, }
            });
        
        quote! { #(#assignments)* }
    }
    
    /// Generate builder convenience methods on the model.
    fn gen_builder_methods(&self) -> TokenStream {
        let model_name = &self.model_name;
        let builder_name = format_ident!("{}Builder", self.model_name);
        let (impl_generics, ty_generics, where_clause) = self.generics.split_for_impl();
        
        // Generate static inference method if we have the right fields
        let infer_method = self.gen_infer_method();
        
        quote! {
            impl #impl_generics #model_name #ty_generics #where_clause {
                /// Create a new builder for this model.
                pub fn builder() -> #builder_name #ty_generics {
                    #builder_name::new()
                }
                
                #infer_method
            }
        }
    }
    
    /// Generate a static `infer` method if applicable.
    fn gen_infer_method(&self) -> TokenStream {
        if self.attrs.data.is_empty() && self.attrs.observations.is_empty() {
            return TokenStream::new();
        }
        
        let params = self.attrs.data.iter()
            .chain(self.attrs.observations.iter().map(|o| &o.field_name))
            .map(|field| {
                let (name, ty) = match field {
                    d @ DataAttribute { .. } => (&d.field_name, &d.field_type),
                    _ => unreachable!(),
                };
                quote! { #name: #ty }
            });
        
        let args = self.attrs.data.iter()
            .chain(self.attrs.observations.iter().map(|o| &o.field_name))
            .map(|field| {
                let name = match field {
                    d @ DataAttribute { .. } => &d.field_name,
                    _ => unreachable!(),
                };
                quote! { #name }
            });
        
        quote! {
            /// Perform inference with the given data and observations.
            pub fn infer(#(#params),*) -> ::std::result::Result<Self, ::aleator_core::model::ModelError> 
            where 
                Self: Default
            {
                Ok(Self {
                    #(#args,)*
                    ..Default::default()
                })
            }
        }
    }
}

/// Extract the base type name from a potentially generic type.
fn extract_base_type(ty: &Type) -> Option<&str> {
    if let Type::Path(type_path) = ty {
        type_path.path.segments.last()
            .map(|seg| seg.ident.to_string().as_str())
    } else {
        None
    }
}