//! Parsing logic for Model derive macro attributes.

use proc_macro2::Span;
use syn::{Attribute, Field, Ident, Token, Type, spanned::Spanned};

/// Model field attributes
#[derive(Clone)]
pub enum FieldAttr {
    /// Parameter with prior distribution
    Param { prior: String, validate: Option<String> },
    /// Input data field
    Data,
}

impl std::fmt::Debug for FieldAttr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Param { prior, validate } => {
                let mut debug = f.debug_struct("Param");
                debug.field("prior", prior);
                if let Some(v) = validate {
                    debug.field("validate", v);
                }
                debug.finish()
            }
            Self::Data => write!(f, "Data"),
        }
    }
}

/// Parsed field information
pub struct ModelField {
    pub name: Ident,
    #[allow(dead_code)]
    pub ty: Type,
    pub attr: FieldAttr,
    #[allow(dead_code)]
    pub span: Span,
}

impl std::fmt::Debug for ModelField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelField")
            .field("name", &self.name.to_string())
            .field("ty", &"<Type>")
            .field("attr", &self.attr)
            .field("span", &"<Span>")
            .finish()
    }
}

/// Parse model fields from a struct
pub fn parse_model_fields(input: &syn::DeriveInput) -> syn::Result<Vec<ModelField>> {
    let fields = match &input.data {
        syn::Data::Struct(data) => match &data.fields {
            syn::Fields::Named(fields) => &fields.named,
            _ => {
                return Err(syn::Error::new_spanned(
                    input,
                    "Model can only be derived for structs with named fields",
                ));
            }
        },
        _ => return Err(syn::Error::new_spanned(input, "Model can only be derived for structs")),
    };

    let mut model_fields = Vec::new();

    for field in fields {
        if let Some(attr) = parse_field_attrs(field)? {
            model_fields.push(ModelField {
                name: field
                    .ident
                    .clone()
                    .ok_or_else(|| syn::Error::new_spanned(field, "Field must have a name"))?,
                ty: field.ty.clone(),
                attr,
                span: field.span(),
            });
        }
    }

    Ok(model_fields)
}

/// Parse model attributes from a field
fn parse_field_attrs(field: &Field) -> syn::Result<Option<FieldAttr>> {
    let mut field_attr = None;

    for attr in &field.attrs {
        if attr.path().is_ident("param") {
            if field_attr.is_some() {
                return Err(syn::Error::new(attr.span(), "Field can only have one model attribute"));
            }
            field_attr = Some(parse_param_attr(attr)?);
        } else if attr.path().is_ident("data") {
            if field_attr.is_some() {
                return Err(syn::Error::new(attr.span(), "Field can only have one model attribute"));
            }
            field_attr = Some(FieldAttr::Data);
        }
    }

    Ok(field_attr)
}

/// Parse #[param(prior = "...")] attribute
fn parse_param_attr(attr: &Attribute) -> syn::Result<FieldAttr> {
    let mut prior_str = None;
    let mut validate_str = None;

    attr.parse_nested_meta(|meta| {
        if meta.path.is_ident("prior") {
            meta.input.parse::<Token![=]>()?;
            let lit_str = meta.input.parse::<syn::LitStr>()?;
            prior_str = Some(lit_str.value());
            Ok(())
        } else if meta.path.is_ident("validate") {
            meta.input.parse::<Token![=]>()?;
            let lit_str = meta.input.parse::<syn::LitStr>()?;
            validate_str = Some(lit_str.value());
            Ok(())
        } else {
            Err(meta.error("Unknown param attribute, expected 'prior' or 'validate'"))
        }
    })?;

    let prior = prior_str.ok_or_else(|| syn::Error::new(attr.span(), "param attribute requires 'prior' argument"))?;

    // Basic validation of distribution name
    validate_distribution_name(&prior)?;

    Ok(FieldAttr::Param {
        prior,
        validate: validate_str,
    })
}

/// Validate distribution name
fn validate_distribution_name(prior_str: &str) -> syn::Result<()> {
    // Extract distribution name (everything before first parenthesis)
    let dist_name = prior_str.split('(').next().unwrap_or("").trim();

    let valid_dists = [
        "normal",
        "uniform",
        "gamma",
        "beta",
        "exponential",
        "bernoulli",
        "categorical",
        "poisson",
    ];

    if !valid_dists.contains(&dist_name) {
        return Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            format!(
                "Unknown distribution '{}'. Valid distributions: {}",
                dist_name,
                valid_dists.join(", ")
            ),
        ));
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_param_attr() {
        let attr: Attribute = syn::parse_quote! {
            #[param(prior = "gamma(2.0, 1.0)")]
        };

        let result = parse_param_attr(&attr).unwrap();

        match result {
            FieldAttr::Param { prior, validate } => {
                assert_eq!(prior, "gamma(2.0, 1.0)");
                assert!(validate.is_none());
            }
            FieldAttr::Data => panic!("parse_param_attr should always return Param variant"),
        }
    }

    #[test]
    fn test_invalid_distribution() {
        let attr: Attribute = syn::parse_quote! {
            #[param(prior = "invalid_dist(1.0)")]
        };

        let result = parse_param_attr(&attr);
        assert!(result.is_err());

        let err = result.unwrap_err();
        assert!(err.to_string().contains("Unknown distribution"));
    }
}
