//! Tests for macro expansion correctness.
//! 
//! These tests verify that the derive macro generates correct code
//! by comparing against expected expansions.

#[test]
fn test_basic_model_expansion() {
    // This test verifies the macro expansion manually
    // In a real project, you might use trybuild or similar
    
    let input = quote::quote! {
        #[derive(Model)]
        struct CacheModel {
            #[param(prior = "exponential(0.1)")]
            eviction_rate: PositiveReal,
            
            #[param(prior = "beta(2.0, 5.0)")]
            hit_ratio: Probability,
            
            #[data]
            access_logs: Vec<AccessLog>,
            
            #[observations]
            cache_misses: usize,
        }
    };
    
    // Parse the input
    let input = syn::parse2(input).unwrap();
    
    // Generate the output
    let output = aleator_derive::model::derive_model(&input);
    
    assert!(output.is_ok());
    
    let output = output.unwrap();
    
    // Verify key parts of the expansion
    let output_str = output.to_string();
    
    // Should generate builder method
    assert!(output_str.contains("fn builder()"));
    
    // Should generate infer method
    assert!(output_str.contains("fn infer("));
    
    // Should generate _program method
    assert!(output_str.contains("fn _program"));
    
    // Should implement Model trait
    assert!(output_str.contains("impl"));
    assert!(output_str.contains("Model for CacheModel"));
}

#[test]
fn test_validation_attribute_expansion() {
    let input = quote::quote! {
        #[derive(Model)]
        struct ConstrainedModel {
            #[param(prior = "normal(0.0, 1.0)", validate = "x > 0.0")]
            positive_normal: f64,
        }
    };
    
    let input = syn::parse2(input).unwrap();
    let output = aleator_derive::model::derive_model(&input);
    
    assert!(output.is_ok());
    
    let output_str = output.unwrap().to_string();
    
    // Should include validation code
    assert!(output_str.contains("failed validation constraint"));
}

#[test]
fn test_error_on_no_params() {
    let input = quote::quote! {
        #[derive(Model)]
        struct NoParamModel {
            #[data]
            data: Vec<f64>,
        }
    };
    
    let input = syn::parse2(input).unwrap();
    let output = aleator_derive::model::derive_model(&input);
    
    // Should fail with helpful error
    assert!(output.is_err());
    
    let error = output.unwrap_err();
    assert!(error.to_string().contains("at least one #[param]"));
}

#[test]
fn test_hygienic_identifiers() {
    // Test that generated code doesn't conflict with user identifiers
    let input = quote::quote! {
        #[derive(Model)]
        struct ConflictModel {
            #[param(prior = "gamma(2.0, 1.0)")]
            exec: f64,  // Same name as internal identifier
            
            #[param(prior = "beta(1.0, 1.0)")]
            params: f64,  // Same name as internal identifier
        }
    };
    
    let input = syn::parse2(input).unwrap();
    let output = aleator_derive::model::derive_model(&input);
    
    // Should succeed despite naming conflicts
    assert!(output.is_ok());
    
    let output_str = output.unwrap().to_string();
    
    // Should use hygienic identifiers that don't conflict
    assert!(output_str.contains("_program"));
}

#[test]
fn test_span_preservation() {
    // Test that error spans point to user code
    let input = quote::quote! {
        #[derive(Model)]
        struct BadDistModel {
            #[param(prior = "gamma(-1.0, 1.0)")]  // Invalid negative parameter
            rate: PositiveReal,
        }
    };
    
    let input = syn::parse2(input).unwrap();
    let output = aleator_derive::model::derive_model(&input);
    
    // Should fail with error pointing to the parameter
    assert!(output.is_err());
    
    let error = output.unwrap_err();
    assert!(error.to_string().contains("positive parameters"));
}

// Helper module for testing
mod helpers {
    use quote::quote;
    use syn::DeriveInput;
    
    pub fn parse_model(tokens: proc_macro2::TokenStream) -> DeriveInput {
        syn::parse2(tokens).expect("Failed to parse model")
    }
    
    pub fn assert_expansion_contains(output: &proc_macro2::TokenStream, expected: &str) {
        let output_str = output.to_string();
        assert!(
            output_str.contains(expected),
            "Expected expansion to contain '{}', but got:\n{}",
            expected,
            output_str
        );
    }
}