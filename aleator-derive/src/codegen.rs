//! Code generation for Model derive macro.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::{DeriveInput, Ident};

use crate::parse::{FieldAttr, ModelField};

/// Generate the Model implementation
#[allow(dead_code)]
pub fn generate_model_impl(input: &DeriveInput, fields: &[ModelField]) -> syn::Result<TokenStream> {
    let struct_name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    // Separate fields by type
    let param_fields: Vec<_> = fields
        .iter()
        .filter(|f| matches!(f.attr, FieldAttr::Param { .. }))
        .collect();

    let data_fields: Vec<_> = fields.iter().filter(|f| matches!(f.attr, FieldAttr::Data)).collect();

    let obs_fields: Vec<_> = fields
        .iter()
        .filter(|f| matches!(f.attr, FieldAttr::Observations))
        .collect();

    // Generate builder method
    let builder_impl = generate_builder_method(struct_name)?;

    // Generate infer method
    let infer_impl = generate_infer_method(struct_name, &data_fields, &obs_fields)?;

    // Generate with_config method
    let with_config_impl = generate_with_config_method(struct_name)?;

    // Generate internal program method
    let program_impl = generate_program_method(&param_fields, &data_fields, &obs_fields)?;

    // Generate parameter info methods
    let param_info_impl = generate_param_info_methods(&param_fields)?;

    Ok(quote! {
        impl #impl_generics #struct_name #ty_generics #where_clause {
            #builder_impl
            #infer_impl
            #with_config_impl
            #program_impl
            #param_info_impl
        }

        // Implement ProbabilisticModel trait
        impl #impl_generics ::aleator_core::model::ProbabilisticModel for #struct_name #ty_generics #where_clause {
            type Params = ::std::collections::HashMap<String, f64>;

            fn validate(&self) -> Result<(), ::aleator_core::model::ModelError> {
                // Validate all parameters have valid priors
                // Prior validation happens at compile time
                // Runtime validation could check data consistency
                Ok(())
            }
        }
    })
}

/// Generate `builder()` method
fn generate_builder_method(struct_name: &Ident) -> syn::Result<TokenStream> {
    let builder_name = format_ident!("{}Builder", struct_name);

    Ok(quote! {
        /// Create a new model builder.
        pub fn builder() -> #builder_name {
            #builder_name::new()
        }
    })
}

/// Generate `infer()` method
fn generate_infer_method(
    _struct_name: &Ident,
    data_fields: &[&ModelField],
    obs_fields: &[&ModelField],
) -> syn::Result<TokenStream> {
    // Only generate if there are data or observation fields
    if data_fields.is_empty() && obs_fields.is_empty() {
        return Ok(TokenStream::new());
    }

    // Generate parameter list for infer method
    let infer_params = data_fields.iter().chain(obs_fields.iter()).map(|f| {
        let name = &f.name;
        let ty = &f.ty;
        quote! { #name: #ty }
    });

    // Generate field assignments
    let field_assigns = data_fields.iter().chain(obs_fields.iter()).map(|f| {
        let name = &f.name;
        quote! { #name }
    });

    Ok(quote! {
        /// Perform inference on this model with the given data and observations.
        ///
        /// This method requires that the model implements Default for parameter fields.
        pub fn infer(
            #(#infer_params),*
        ) -> Result<::aleator_core::model::Posterior<Self>, ::aleator_core::model::ModelError>
        where
            Self: Default
        {
            let model = Self {
                #(#field_assigns,)*
                ..Default::default()
            };

            // Use default sampling configuration
            let config = ::aleator_core::model::SamplingConfig::default();
            Self::with_config(config).infer_with_model(model)
        }
    })
}

/// Generate `with_config()` method
fn generate_with_config_method(struct_name: &Ident) -> syn::Result<TokenStream> {
    let builder_name = format_ident!("{}Builder", struct_name);

    Ok(quote! {
        /// Create a model builder with custom sampling configuration.
        pub fn with_config(config: ::aleator_core::model::SamplingConfig) -> #builder_name {
            #builder_name::with_config(config)
        }
    })
}

/// Generate internal _`program()` method that creates the probabilistic program
fn generate_program_method(
    param_fields: &[&ModelField],
    _data_fields: &[&ModelField],
    obs_fields: &[&ModelField],
) -> syn::Result<TokenStream> {
    // Use mixed_site for hygienic identifiers
    let mixed_site = Span::mixed_site();
    let exec_ident = Ident::new("exec", mixed_site);
    let params_ident = Ident::new("params", mixed_site);

    // Generate sampling statements for parameters
    let param_samples = param_fields.iter().map(|f| {
        let name = &f.name;
        let name_str = name.to_string();
        let ty = &f.ty;

        if let FieldAttr::Param { prior, validate } = &f.attr {
            // Check if the type is PositiveReal, Probability, or plain f64
            let sample_stmt = if let syn::Type::Path(path) = ty {
                if let Some(segment) = path.path.segments.last() {
                    match segment.ident.to_string().as_str() {
                        "PositiveReal" => quote_spanned! {f.span=>
                            let sampled_value = #exec_ident.sample(#name_str, &#prior)?;
                            let #name = ::aleator_core::types::PositiveReal::from_f64(sampled_value)
                                .ok_or_else(|| ::aleator::program::ProgramError::InvalidValue(
                                    format!("Sampled value for '{}' is invalid for PositiveReal constraint", #name_str)
                                ))?;
                        },
                        "Probability" => quote_spanned! {f.span=>
                            let sampled_value = #exec_ident.sample(#name_str, &#prior)?;
                            let #name = ::aleator_core::types::Probability::from_f64(sampled_value)
                                .ok_or_else(|| ::aleator::program::ProgramError::InvalidValue(
                                    format!("Sampled value for '{}' is invalid for Probability constraint", #name_str)
                                ))?;
                        },
                        _ => quote_spanned! {f.span=>
                            let #name = #exec_ident.sample(#name_str, &#prior)?;
                        },
                    }
                } else {
                    quote_spanned! {f.span=>
                        let #name = #exec_ident.sample(#name_str, &#prior)?;
                    }
                }
            } else {
                quote_spanned! {f.span=>
                    let #name = #exec_ident.sample(#name_str, &#prior)?;
                }
            };

            // Add validation if specified
            if let Some(validate_expr) = validate {
                quote_spanned! {f.span=>
                    #sample_stmt
                    if !(#validate_expr) {
                        return Err(::aleator::program::ProgramError::InvalidValue(
                            format!("Parameter '{}' failed validation constraint", #name_str)
                        ));
                    }
                }
            } else {
                sample_stmt
            }
        } else {
            unreachable!()
        }
    });

    // Generate observation statements
    let observations = obs_fields.iter().map(|_| {
        // TODO: Observations need to specify their likelihood function
        // For now, we skip observation handling in the derive macro
        quote! {}
    });

    // Generate parameter collection
    let param_collection = param_fields.iter().map(|f| {
        let name = &f.name;
        let name_str = name.to_string();
        quote! {
            #params_ident.insert(#name_str.to_string(), #name.to_f64());
        }
    });

    Ok(quote! {
        /// Internal method to create the probabilistic program.
        fn _program<R: ::rand::Rng>(
            &self,
            #exec_ident: &mut ::aleator::program::Executor<R>,
        ) -> Result<Self::Params, ::aleator::program::ProgramError> {
            use ::aleator_core::distributions::*;

            // Sample parameters
            #(#param_samples)*

            // Add observations
            #(#observations)*

            // Return sampled parameters
            let mut #params_ident = ::std::collections::HashMap::new();
            #(#param_collection)*

            Ok(#params_ident)
        }
    })
}

/// Generate parameter info methods
fn generate_param_info_methods(param_fields: &[&ModelField]) -> syn::Result<TokenStream> {
    let param_names: Vec<_> = param_fields.iter().map(|f| f.name.to_string()).collect();

    let param_priors: Vec<_> = param_fields
        .iter()
        .map(|f| {
            if let FieldAttr::Param { prior, .. } = &f.attr {
                quote!(#prior).to_string()
            } else {
                unreachable!()
            }
        })
        .collect();

    Ok(quote! {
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
    })
}

/// Generate the model builder struct
#[allow(dead_code)]
pub fn generate_builder_struct(input: &DeriveInput, fields: &[ModelField]) -> syn::Result<TokenStream> {
    let struct_name = &input.ident;
    let builder_name = format_ident!("{}Builder", struct_name);
    let vis = &input.vis;

    // Extract data and observation fields for builder
    let data_fields: Vec<_> = fields.iter().filter(|f| matches!(f.attr, FieldAttr::Data)).collect();

    let obs_fields: Vec<_> = fields
        .iter()
        .filter(|f| matches!(f.attr, FieldAttr::Observations))
        .collect();

    // Generate builder fields
    let builder_fields = data_fields.iter().chain(obs_fields.iter()).map(|f| {
        let name = &f.name;
        let ty = &f.ty;
        quote! {
            #name: Option<#ty>
        }
    });

    // Generate field initializers
    let field_inits: Vec<_> = data_fields
        .iter()
        .chain(obs_fields.iter())
        .map(|f| {
            let name = &f.name;
            quote! { #name: None }
        })
        .collect();

    // Generate builder methods
    let builder_methods = generate_builder_methods(&builder_name, struct_name, &data_fields, &obs_fields)?;

    Ok(quote! {
        /// Builder for [`#struct_name`] model.
        #vis struct #builder_name {
            config: ::aleator_core::model::SamplingConfig,
            #(#builder_fields),*
        }

        impl #builder_name {
            /// Create a new builder with default configuration.
            pub fn new() -> Self {
                Self {
                    config: ::aleator_core::model::SamplingConfig::default(),
                    #(#field_inits),*
                }
            }

            /// Create a new builder with custom configuration.
            pub fn with_config(config: ::aleator_core::model::SamplingConfig) -> Self {
                Self {
                    config,
                    #(#field_inits),*
                }
            }

            #builder_methods
        }

        impl Default for #builder_name {
            fn default() -> Self {
                Self::new()
            }
        }
    })
}

/// Generate builder setter methods
fn generate_builder_methods(
    _builder_name: &Ident,
    struct_name: &Ident,
    data_fields: &[&ModelField],
    obs_fields: &[&ModelField],
) -> syn::Result<TokenStream> {
    // Generate setters for data fields
    let data_setters = data_fields.iter().map(|f| {
        let name = &f.name;
        let ty = &f.ty;
        quote! {
            /// Set the #name data.
            pub fn #name(mut self, value: #ty) -> Self {
                self.#name = Some(value);
                self
            }
        }
    });

    // Generate setters for observation fields
    let obs_setters = obs_fields.iter().map(|f| {
        let name = &f.name;
        let ty = &f.ty;
        quote! {
            /// Set the #name observations.
            pub fn #name(mut self, value: #ty) -> Self {
                self.#name = Some(value);
                self
            }
        }
    });

    // Generate build method
    let build_checks = data_fields.iter().chain(obs_fields.iter()).map(|f| {
        let name = &f.name;
        let name_str = name.to_string();
        quote! {
            let #name = self.#name
                .ok_or_else(|| ::aleator_core::model::ModelError::MissingField(#name_str.to_string()))?;
        }
    });

    let field_assigns = data_fields.iter().chain(obs_fields.iter()).map(|f| {
        let name = &f.name;
        quote! { #name }
    });

    Ok(quote! {
        #(#data_setters)*
        #(#obs_setters)*

        /// Build the model and run inference.
        ///
        /// This method requires that the model implements Default for parameter fields.
        pub fn infer(self) -> Result<::aleator_core::model::Posterior<#struct_name>, ::aleator_core::model::ModelError>
        where
            #struct_name: Default
        {
            // Check all required fields are set
            #(#build_checks)*

            // Create model instance
            let model = #struct_name {
                #(#field_assigns,)*
                ..Default::default()
            };

            self.infer_with_model(model)
        }

        /// Run inference with a pre-constructed model instance.
        pub fn infer_with_model(
            self,
            model: #struct_name
        ) -> Result<::aleator_core::model::Posterior<#struct_name>, ::aleator_core::model::ModelError> {
            use ::aleator::inference::{ForwardSampler, Inference};
            use ::aleator::program::Program;
            use ::rand::SeedableRng;

            // Create the inference algorithm
            let mut sampler = ForwardSampler::new(self.config.num_samples);

            // Create the program
            let program = Program::new(move |exec| model._program(exec));

            // Run inference
            let mut rng = if let Some(seed) = self.config.seed {
                ::rand::rngs::StdRng::seed_from_u64(seed)
            } else {
                ::rand::rngs::StdRng::from_entropy()
            };

            let traces = sampler.infer(&program, &mut rng)?;

            // Convert traces to posterior
            let samples: Vec<::std::collections::HashMap<String, f64>> = traces.iter()
                .map(|trace| {
                    trace.sites()
                        .filter_map(|(addr, site)| {
                            if !site.is_observed() {
                                Some((addr.to_string(), site.value))
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .collect();

            let log_probs: Vec<f64> = traces.iter()
                .map(|trace| trace.log_prob())
                .collect();

            Ok(::aleator_core::model::Posterior::new(model, samples, self.config, log_probs))
        }
    })
}
