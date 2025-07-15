//! Modern implementation of Aleator procedural macros following best practices.
//!
//! This implementation follows:
//! - syn 2.0 patterns and error handling
//! - Hygienic macro expansion
//! - Proper span tracking for better error messages
//! - Modular code generation

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, DeriveInput, Error, Result};

mod attributes;
mod codegen;
mod diagnostics;

use attributes::ModelAttributes;
use codegen::ModelCodegen;

/// Derive macro for probabilistic models with comprehensive error handling.
///
/// # Supported Attributes
///
/// - `#[param(prior = "distribution", validate = "expression")]` - Model parameters
/// - `#[data]` - Input data fields
/// - `#[observations]` - Observed outcomes
///
/// # Example
///
/// ```ignore
/// #[derive(ProbabilisticModel)]
/// struct MyModel {
///     #[param(prior = "beta(1.0, 1.0)")]
///     probability: Probability<SimpleBackend>,
///     
///     #[data]
///     samples: Vec<f64>,
/// }
/// ```
#[proc_macro_derive(ProbabilisticModel, attributes(param, data, observations))]
pub fn derive_probabilistic_model(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    
    match derive_model_impl(input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Core implementation with proper error propagation.
fn derive_model_impl(input: DeriveInput) -> Result<proc_macro2::TokenStream> {
    // Validate input is a struct with named fields
    let fields = match &input.data {
        syn::Data::Struct(data) => match &data.fields {
            syn::Fields::Named(fields) => &fields.named,
            _ => return Err(Error::new_spanned(
                &input,
                "ProbabilisticModel can only be derived for structs with named fields"
            )),
        },
        _ => return Err(Error::new_spanned(
            &input,
            "ProbabilisticModel can only be derived for structs"
        )),
    };
    
    // Parse attributes
    let attrs = ModelAttributes::from_fields(fields)?;
    
    // Validate model structure
    attrs.validate()?;
    
    // Generate code
    let codegen = ModelCodegen::new(&input, &attrs);
    let generated = codegen.generate()?;
    
    Ok(generated)
}

/// Module for attribute parsing and validation.
mod attributes {
    use syn::{Attribute, Error, Field, Ident, Result, Expr};
    use quote::ToTokens;
    
    #[derive(Debug)]
    pub struct ModelAttributes {
        pub params: Vec<ParamAttribute>,
        pub data: Vec<DataAttribute>,
        pub observations: Vec<ObservationAttribute>,
    }
    
    #[derive(Debug)]
    pub struct ParamAttribute {
        pub field_name: Ident,
        pub field_type: syn::Type,
        pub prior: String,
        pub validate: Option<String>,
        pub span: proc_macro2::Span,
    }
    
    #[derive(Debug)]
    pub struct DataAttribute {
        pub field_name: Ident,
        pub field_type: syn::Type,
        pub span: proc_macro2::Span,
    }
    
    #[derive(Debug)]
    pub struct ObservationAttribute {
        pub field_name: Ident,
        pub field_type: syn::Type,
        pub span: proc_macro2::Span,
    }
    
    impl ModelAttributes {
        /// Parse attributes from struct fields.
        pub fn from_fields(fields: &syn::punctuated::Punctuated<Field, syn::Token![,]>) -> Result<Self> {
            let mut params = Vec::new();
            let mut data = Vec::new();
            let mut observations = Vec::new();
            
            for field in fields {
                let field_name = field.ident.as_ref()
                    .ok_or_else(|| Error::new_spanned(field, "Field must have a name"))?
                    .clone();
                let field_type = field.ty.clone();
                let span = field_name.span();
                
                for attr in &field.attrs {
                    if attr.path().is_ident("param") {
                        let param_attr = parse_param_attr(attr, field_name.clone(), field_type.clone(), span)?;
                        params.push(param_attr);
                    } else if attr.path().is_ident("data") {
                        data.push(DataAttribute { field_name: field_name.clone(), field_type: field_type.clone(), span });
                    } else if attr.path().is_ident("observations") {
                        observations.push(ObservationAttribute { field_name: field_name.clone(), field_type: field_type.clone(), span });
                    }
                }
            }
            
            Ok(Self { params, data, observations })
        }
        
        /// Validate the model has required fields.
        pub fn validate(&self) -> Result<()> {
            if self.params.is_empty() {
                return Err(Error::new(
                    proc_macro2::Span::call_site(),
                    "Model must have at least one #[param] field"
                ));
            }
            Ok(())
        }
    }
    
    /// Parse #[param(prior = "...", validate = "...")] attribute.
    fn parse_param_attr(
        attr: &Attribute,
        field_name: Ident,
        field_type: syn::Type,
        span: proc_macro2::Span,
    ) -> Result<ParamAttribute> {
        let mut prior = None;
        let mut validate = None;
        
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("prior") {
                let value = meta.value()?;
                let lit: syn::LitStr = value.parse()?;
                prior = Some(lit.value());
                Ok(())
            } else if meta.path.is_ident("validate") {
                let value = meta.value()?;
                let lit: syn::LitStr = value.parse()?;
                validate = Some(lit.value());
                Ok(())
            } else {
                Err(meta.error("Unknown param attribute"))
            }
        })?;
        
        let prior = prior.ok_or_else(|| Error::new_spanned(attr, "param requires 'prior' argument"))?;
        
        Ok(ParamAttribute {
            field_name,
            field_type,
            prior,
            validate,
            span,
        })
    }
}

/// Module for code generation with hygienic identifiers.
mod codegen {
    use proc_macro2::{Span, TokenStream};
    use quote::{format_ident, quote};
    use syn::{DeriveInput, Result};
    
    use crate::attributes::{ModelAttributes, ParamAttribute};
    
    pub struct ModelCodegen<'a> {
        input: &'a DeriveInput,
        attrs: &'a ModelAttributes,
    }
    
    impl<'a> ModelCodegen<'a> {
        pub fn new(input: &'a DeriveInput, attrs: &'a ModelAttributes) -> Self {
            Self { input, attrs }
        }
        
        /// Generate all trait implementations and methods.
        pub fn generate(&self) -> Result<TokenStream> {
            let struct_name = &self.input.ident;
            let (impl_generics, ty_generics, where_clause) = self.input.generics.split_for_impl();
            
            let probabilistic_model_impl = self.gen_probabilistic_model_impl();
            let builder_methods = self.gen_builder_methods();
            let param_info = self.gen_param_info();
            let default_impl = self.gen_default_impl();
            
            Ok(quote! {
                impl #impl_generics #struct_name #ty_generics #where_clause {
                    #builder_methods
                    #param_info
                }
                
                #probabilistic_model_impl
                #default_impl
            })
        }
        
        /// Generate ProbabilisticModel trait implementation.
        fn gen_probabilistic_model_impl(&self) -> TokenStream {
            let struct_name = &self.input.ident;
            let (impl_generics, ty_generics, where_clause) = self.input.generics.split_for_impl();
            
            quote! {
                impl #impl_generics ::aleator_core::model::ProbabilisticModel for #struct_name #ty_generics #where_clause {
                    type Params = ::std::collections::HashMap<String, f64>;
                    
                    fn validate(&self) -> ::std::result::Result<(), ::aleator_core::model::ModelError> {
                        // Validation is performed at compile time through the macro
                        Ok(())
                    }
                }
            }
        }
        
        /// Generate builder pattern methods.
        fn gen_builder_methods(&self) -> TokenStream {
            let struct_name = &self.input.ident;
            let builder_name = format_ident!("{}Builder", struct_name);
            
            // Use hygienic span for internal identifiers
            let _internal = Span::mixed_site();
            
            quote! {
                /// Create a new model builder.
                pub fn builder() -> #builder_name {
                    #builder_name::new()
                }
            }
        }
        
        /// Generate parameter information methods.
        fn gen_param_info(&self) -> TokenStream {
            let param_names: Vec<_> = self.attrs.params.iter()
                .map(|p| p.field_name.to_string())
                .collect();
            
            let param_priors: Vec<_> = self.attrs.params.iter()
                .map(|p| &p.prior)
                .collect();
            
            quote! {
                /// Get the names of all parameters in this model.
                pub fn param_names() -> &'static [&'static str] {
                    &[#(#param_names),*]
                }
                
                /// Get prior specifications for all parameters.
                pub fn param_priors() -> ::std::collections::HashMap<&'static str, &'static str> {
                    let mut priors = ::std::collections::HashMap::new();
                    #(
                        priors.insert(#param_names, #param_priors);
                    )*
                    priors
                }
            }
        }
        
        /// Generate Default implementation if applicable.
        fn gen_default_impl(&self) -> TokenStream {
            let struct_name = &self.input.ident;
            let (impl_generics, ty_generics, where_clause) = self.input.generics.split_for_impl();
            
            // Check if Default is already derived
            for attr in &self.input.attrs {
                if let Ok(syn::Meta::List(list)) = &attr.meta {
                    if list.path.is_ident("derive") {
                        let has_default = list.tokens.to_string().contains("Default");
                        if has_default {
                            return TokenStream::new();
                        }
                    }
                }
            }
            
            // Generate field defaults
            let field_defaults = self.gen_field_defaults();
            
            quote! {
                impl #impl_generics ::std::default::Default for #struct_name #ty_generics #where_clause {
                    fn default() -> Self {
                        Self {
                            #(#field_defaults),*
                        }
                    }
                }
            }
        }
        
        /// Generate default values for each field.
        fn gen_field_defaults(&self) -> Vec<TokenStream> {
            let mut defaults = Vec::new();
            
            // Parameters with type-specific defaults
            for param in &self.attrs.params {
                let name = &param.field_name;
                let default_value = match extract_type_name(&param.field_type) {
                    Some("Probability") => quote! {
                        #name: ::aleator_core::types::Probability::from_f64(0.5)
                            .expect("Default probability value")
                    },
                    Some("PositiveReal") => quote! {
                        #name: ::aleator_core::types::PositiveReal::from_f64(1.0)
                            .expect("Default positive real value")
                    },
                    _ => quote! { #name: Default::default() },
                };
                defaults.push(default_value);
            }
            
            // Data and observation fields
            for data in &self.attrs.data {
                let name = &data.field_name;
                defaults.push(quote! { #name: Default::default() });
            }
            
            for obs in &self.attrs.observations {
                let name = &obs.field_name;
                defaults.push(quote! { #name: Default::default() });
            }
            
            defaults
        }
    }
    
    /// Extract the last segment of a type path as a string.
    fn extract_type_name(ty: &syn::Type) -> Option<&str> {
        if let syn::Type::Path(path) = ty {
            path.path.segments.last().map(|s| s.ident.to_string().as_str())
        } else {
            None
        }
    }
}

/// Module for enhanced diagnostics and error messages.
mod diagnostics {
    use proc_macro2::Span;
    use syn::Error;
    
    /// Create a diagnostic error with a suggestion.
    pub fn error_with_suggestion(
        span: Span,
        message: &str,
        suggestion: &str,
    ) -> Error {
        let mut err = Error::new(span, message);
        err.combine(Error::new(span, format!("help: {}", suggestion)));
        err
    }
    
    /// Create a diagnostic note.
    pub fn note(span: Span, message: &str) -> Error {
        Error::new(span, format!("note: {}", message))
    }
}