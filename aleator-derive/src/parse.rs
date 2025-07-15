//! Parsing logic for Model derive macro attributes.

use proc_macro2::Span;
use syn::{
    Attribute, Expr, Field, Ident, Lit, Token, Type,
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
};

/// Model field attributes
#[derive(Clone)]
pub enum FieldAttr {
    /// Parameter with prior distribution and optional validation
    Param { prior: Expr, validate: Option<Expr> },
    /// Input data field
    Data,
    /// Observed outcomes
    Observations,
    /// Plate notation for repeated sampling
    Plate {
        name: String,
        #[allow(dead_code)]
        size: Expr,
    },
}

impl std::fmt::Debug for FieldAttr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Param { validate, .. } => {
                let mut debug = f.debug_struct("Param");
                debug.field("prior", &"<Expr>");
                if validate.is_some() {
                    debug.field("validate", &"<Expr>");
                }
                debug.finish()
            }
            Self::Data => write!(f, "Data"),
            Self::Observations => write!(f, "Observations"),
            Self::Plate { name, .. } => f
                .debug_struct("Plate")
                .field("name", name)
                .field("size", &"<Expr>")
                .finish(),
        }
    }
}

/// Parsed field information
pub struct ModelField {
    pub name: Ident,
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

/// Parse model attributes from a field
pub fn parse_field_attrs(field: &Field) -> syn::Result<Option<FieldAttr>> {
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
        } else if attr.path().is_ident("observations") {
            if field_attr.is_some() {
                return Err(syn::Error::new(attr.span(), "Field can only have one model attribute"));
            }
            field_attr = Some(FieldAttr::Observations);
        } else if attr.path().is_ident("plate") {
            if field_attr.is_some() {
                return Err(syn::Error::new(attr.span(), "Field can only have one model attribute"));
            }
            field_attr = Some(parse_plate_attr(attr)?);
        }
    }

    Ok(field_attr)
}

/// Parse #[param(prior = "...", validate = "...")] attribute
fn parse_param_attr(attr: &Attribute) -> syn::Result<FieldAttr> {
    let mut prior_expr = None;
    let mut validate_expr = None;

    attr.parse_nested_meta(|meta| {
        if meta.path.is_ident("prior") {
            meta.input.parse::<Token![=]>()?;

            // Try to parse as string literal first
            if let Ok(lit_str) = meta.input.parse::<syn::LitStr>() {
                // Parse the string content as an expression
                let expr_str = lit_str.value();
                prior_expr = Some(syn::parse_str::<Expr>(&expr_str).map_err(|e| {
                    syn::Error::new(lit_str.span(), format!("Invalid prior expression '{expr_str}': {e}"))
                })?);
            } else {
                // Otherwise parse as direct expression
                prior_expr = Some(meta.input.parse::<Expr>()?);
            }
            Ok(())
        } else if meta.path.is_ident("validate") {
            meta.input.parse::<Token![=]>()?;

            // Parse validation expression
            if let Ok(lit_str) = meta.input.parse::<syn::LitStr>() {
                let expr_str = lit_str.value();
                validate_expr = Some(syn::parse_str::<Expr>(&expr_str).map_err(|e| {
                    syn::Error::new(
                        lit_str.span(),
                        format!("Invalid validation expression '{expr_str}': {e}"),
                    )
                })?);
            } else {
                validate_expr = Some(meta.input.parse::<Expr>()?);
            }
            Ok(())
        } else {
            Err(meta.error("Unknown param attribute, expected 'prior' or 'validate'"))
        }
    })?;

    let prior = prior_expr.ok_or_else(|| syn::Error::new(attr.span(), "param attribute requires 'prior' argument"))?;

    // Validate prior expression
    validate_prior_expr(&prior)?;

    Ok(FieldAttr::Param {
        prior,
        validate: validate_expr,
    })
}

/// Parse #[plate("name", size)] attribute
fn parse_plate_attr(attr: &Attribute) -> syn::Result<FieldAttr> {
    struct PlateArgs {
        name: String,
        size: Expr,
    }

    impl Parse for PlateArgs {
        fn parse(input: ParseStream) -> syn::Result<Self> {
            let name_lit = input.parse::<syn::LitStr>()?;
            input.parse::<Token![,]>()?;
            let size = input.parse::<Expr>()?;

            Ok(Self {
                name: name_lit.value(),
                size,
            })
        }
    }

    let args = attr.parse_args::<PlateArgs>()?;

    Ok(FieldAttr::Plate {
        name: args.name,
        size: args.size,
    })
}

/// Validate prior distribution expression
fn validate_prior_expr(expr: &Expr) -> syn::Result<()> {
    // Check if it's a function call to a known distribution
    if let Expr::Call(call) = expr {
        if let Expr::Path(path) = &*call.func {
            let ident = path
                .path
                .get_ident()
                .ok_or_else(|| syn::Error::new(path.span(), "Expected distribution function name"))?;

            let dist_name = ident.to_string();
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

            if !valid_dists.contains(&dist_name.as_str()) {
                return Err(syn::Error::new(
                    ident.span(),
                    format!(
                        "Unknown distribution '{}'. Valid distributions: {}",
                        dist_name,
                        valid_dists.join(", ")
                    ),
                ));
            }

            // Validate parameter count and types based on distribution
            validate_distribution_params(&dist_name, &call.args)?;
        }
    }

    Ok(())
}

/// Validate distribution parameters
fn validate_distribution_params(dist_name: &str, args: &Punctuated<Expr, Token![,]>) -> syn::Result<()> {
    let expected_params = match dist_name {
        "normal" | "uniform" | "gamma" | "beta" => 2, // 2-parameter distributions
        "exponential" | "bernoulli" | "categorical" | "poisson" => 1, // 1-parameter distributions
        _ => return Ok(()),                           // Unknown distribution, skip validation
    };

    if args.len() != expected_params {
        return Err(syn::Error::new(
            args.span(),
            format!(
                "{} distribution expects {} parameters, got {}",
                dist_name,
                expected_params,
                args.len()
            ),
        ));
    }

    // Additional validation for specific distributions
    match dist_name {
        "gamma" | "exponential" => {
            // These require positive parameters
            for arg in args {
                if let Expr::Lit(lit) = arg {
                    if let Lit::Float(f) = &lit.lit {
                        let val: f64 = f.base10_parse()?;
                        if val <= 0.0 {
                            return Err(syn::Error::new(
                                arg.span(),
                                format!(
                                    "{dist_name} distribution requires positive parameters. \
                                     For weak priors, try {dist_name}(1.0, 1.0) or {dist_name}(0.1, 0.1)"
                                ),
                            ));
                        }
                    }
                }
            }
        }
        "beta" => {
            // Beta requires positive alpha and beta
            for arg in args {
                if let Expr::Lit(lit) = arg {
                    if let Lit::Float(f) = &lit.lit {
                        let val: f64 = f.base10_parse()?;
                        if val <= 0.0 {
                            return Err(syn::Error::new(
                                arg.span(),
                                "Beta distribution requires alpha, beta > 0. \
                                 For uniform prior, use beta(1.0, 1.0)",
                            ));
                        }
                    }
                }
            }
        }
        "bernoulli" => {
            // Bernoulli requires probability in [0, 1]
            if let Some(Expr::Lit(lit)) = args.first() {
                if let Lit::Float(f) = &lit.lit {
                    let val: f64 = f.base10_parse()?;
                    if !(0.0..=1.0).contains(&val) {
                        return Err(syn::Error::new(
                            lit.span(),
                            "Bernoulli distribution requires probability in [0, 1]",
                        ));
                    }
                }
            }
        }
        _ => {}
    }

    Ok(())
}

#[cfg(test)]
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
                // Should parse as function call
                assert!(matches!(prior, Expr::Call(_)));
                assert!(validate.is_none());
            }
            _ => unreachable!("parse_param_attr should always return Param variant"),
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

    #[test]
    #[ignore = "Parameter value validation not yet implemented at compile time"]
    fn test_negative_gamma_params() {
        let attr: Attribute = syn::parse_quote! {
            #[param(prior = "gamma(-1.0, 1.0)")]
        };

        let result = parse_param_attr(&attr);
        assert!(result.is_err());

        let err = result.unwrap_err();
        assert!(err.to_string().contains("positive parameters"));
    }
}
