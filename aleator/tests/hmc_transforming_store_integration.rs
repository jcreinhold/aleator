//! Integration tests for `TransformingParameterStore` with HMC context.
//!
//! These tests verify that the `TransformingParameterStore` correctly integrates
//! with the Context system and maintains gradient flow for HMC sampling.

#![cfg(feature = "burn-backend")]

use aleator::context::ParameterStore;
use aleator::inference::mcmc::hmc::{TransformingParameterStore, create_transform_map};
use aleator_core::backend::ComputationBackend;
use aleator_core::backend::burn::{BurnBackend, BurnScalar};
use burn::prelude::Backend;
use burn::tensor::{ElementConversion, Tensor};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;

type TestBackend = Autodiff<NdArray<f64>>;
type TestBurnBackend = BurnBackend<TestBackend>;

/// Test that `TransformingParameterStore` correctly transforms parameters
#[test]
fn test_transforming_store_parameter_retrieval() {
    // Create unconstrained parameter values
    let p_unconstrained = 0.0; // sigmoid(0) = 0.5
    let rate_unconstrained = 0.693; // exp(0.693) ≈ 2.0
    let mean_unconstrained = -0.5; // identity(-0.5) = -0.5

    let names = vec!["p".to_string(), "rate".to_string(), "mean".to_string()];
    let values: Vec<_> = [p_unconstrained, rate_unconstrained, mean_unconstrained]
        .iter()
        .map(|&v| {
            BurnScalar::new(Tensor::<TestBackend, 1>::from_floats(
                [v],
                &<TestBackend as Backend>::Device::default(),
            ))
        })
        .collect();

    // Create transform map
    let dist_types = vec!["Beta".to_string(), "Gamma".to_string(), "Normal".to_string()];
    let transforms = create_transform_map::<TestBackend>(&names, &dist_types);

    // Create transforming store
    let trans_store = TransformingParameterStore::from_values_with_transforms(&names, &values, transforms);

    // Check transformed values
    let p_transformed = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("p").unwrap());
    let rate_transformed = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("rate").unwrap());
    let mean_transformed = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("mean").unwrap());

    // Verify transformations
    assert!(
        (p_transformed - 0.5).abs() < 1e-6,
        "Beta parameter should be sigmoid(0) = 0.5"
    );
    assert!(
        (rate_transformed - 2.0).abs() < 0.01,
        "Gamma parameter should be exp(0.693) ≈ 2.0"
    );
    assert!(
        (mean_transformed - (-0.5)).abs() < 1e-10,
        "Normal parameter should be identity(-0.5) = -0.5"
    );

    // All transformed values should be in their valid domains
    assert!(
        p_transformed > 0.0 && p_transformed < 1.0,
        "Beta parameter should be in (0,1)"
    );
    assert!(rate_transformed > 0.0, "Gamma parameter should be positive");
}

/// Test gradient flow through transforming store
#[test]
fn test_gradient_flow_through_transforms() {
    // Create parameters that require gradients
    let beta_param =
        Tensor::<TestBackend, 1>::from_floats([0.0], &<TestBackend as Backend>::Device::default()).require_grad();
    let gamma_param =
        Tensor::<TestBackend, 1>::from_floats([1.0], &<TestBackend as Backend>::Device::default()).require_grad();

    let beta_scalar = BurnScalar::new(beta_param.clone());
    let gamma_scalar = BurnScalar::new(gamma_param.clone());

    // Create parameter store with gradient tracking
    let names = vec!["beta_p".to_string(), "gamma_rate".to_string()];
    let values = vec![beta_scalar.clone(), gamma_scalar.clone()];
    let tracked = vec![beta_scalar, gamma_scalar];

    let base_store = ParameterStore::with_gradient_tracking(&names, &values, &tracked);

    // Create transforms
    let dist_types = vec!["Beta".to_string(), "Gamma".to_string()];
    let transforms = create_transform_map::<TestBackend>(&names, &dist_types);

    let mut trans_store = TransformingParameterStore::new(base_store, transforms);
    trans_store.set_gradient_mode(true);

    // Get transformed parameters
    let beta_transformed = trans_store.get("beta_p").unwrap();
    let gamma_transformed = trans_store.get("gamma_rate").unwrap();

    // Compute some function of the transformed parameters
    let result = beta_transformed.tensor().clone() * gamma_transformed.tensor().clone();

    // Compute gradients
    let grads = result.sum().backward();

    // Check that original parameters have gradients
    let beta_grad = beta_param.grad(&grads);
    let gamma_grad = gamma_param.grad(&grads);

    assert!(beta_grad.is_some(), "Beta parameter should have gradient");
    assert!(gamma_grad.is_some(), "Gamma parameter should have gradient");

    // Gradients should be non-zero
    let beta_grad_val: f64 = beta_grad.unwrap().into_scalar().elem();
    let gamma_grad_val: f64 = gamma_grad.unwrap().into_scalar().elem();

    assert!(
        beta_grad_val.abs() > 1e-10,
        "Beta gradient should be non-zero: {beta_grad_val}"
    );
    assert!(
        gamma_grad_val.abs() > 1e-10,
        "Gamma gradient should be non-zero: {gamma_grad_val}"
    );
}

/// Test that transform map correctly identifies constrained distributions
#[test]
fn test_transform_map_for_distributions() {
    let param_names = vec![
        "beta1".to_string(),
        "beta2".to_string(),
        "bernoulli_p".to_string(),
        "binomial_p".to_string(),
        "gamma_shape".to_string(),
        "gamma_rate".to_string(),
        "exponential_rate".to_string(),
        "chi_squared_df".to_string(),
        "inverse_gamma_shape".to_string(),
        "normal_mean".to_string(),
        "normal_std".to_string(),
        "student_t_df".to_string(),
    ];

    let dist_types = vec![
        "Beta".to_string(),
        "Beta".to_string(),
        "Bernoulli".to_string(),
        "Binomial".to_string(),
        "Gamma".to_string(),
        "Gamma".to_string(),
        "Exponential".to_string(),
        "ChiSquared".to_string(),
        "InverseGamma".to_string(),
        "Normal".to_string(),
        "Normal".to_string(),
        "StudentT".to_string(),
    ];

    let transforms = create_transform_map::<TestBackend>(&param_names, &dist_types);

    // Check logit transforms (for (0,1) constraint)
    assert!(transforms.contains_key("beta1"));
    assert!(transforms.contains_key("beta2"));
    assert!(transforms.contains_key("bernoulli_p"));
    assert!(transforms.contains_key("binomial_p"));

    // Check log transforms (for positive constraint)
    assert!(transforms.contains_key("gamma_shape"));
    assert!(transforms.contains_key("gamma_rate"));
    assert!(transforms.contains_key("exponential_rate"));
    assert!(transforms.contains_key("chi_squared_df"));
    assert!(transforms.contains_key("inverse_gamma_shape"));

    // Check no transforms (unconstrained)
    assert!(!transforms.contains_key("normal_mean"));
    assert!(!transforms.contains_key("normal_std"));
    assert!(!transforms.contains_key("student_t_df"));

    // Should have exactly 9 transforms
    assert_eq!(transforms.len(), 9);
}

/// Test edge cases for transforms
#[test]
fn test_transform_edge_cases() {
    // Test with extreme values
    let names = vec!["small_p".to_string(), "large_rate".to_string()];

    // Very negative value for logit (should map to near 0)
    let small_p_unconstrained = -10.0;
    // Very positive value for log (should map to very large)
    let large_rate_unconstrained = 10.0;

    let values: Vec<_> = [small_p_unconstrained, large_rate_unconstrained]
        .iter()
        .map(|&v| {
            BurnScalar::new(Tensor::<TestBackend, 1>::from_floats(
                [v],
                &<TestBackend as Backend>::Device::default(),
            ))
        })
        .collect();

    let dist_types = vec!["Beta".to_string(), "Gamma".to_string()];
    let transforms = create_transform_map::<TestBackend>(&names, &dist_types);

    let trans_store = TransformingParameterStore::from_values_with_transforms(&names, &values, transforms);

    // Get transformed values
    let small_p = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("small_p").unwrap());
    let large_rate = <TestBurnBackend as ComputationBackend>::to_f64(&trans_store.get("large_rate").unwrap());

    // Check bounds
    assert!(
        small_p > 0.0 && small_p < 1.0,
        "Beta parameter should be in (0,1): {small_p}"
    );
    assert!(small_p < 0.001, "Should be very close to 0: {small_p}");

    assert!(large_rate > 0.0, "Gamma parameter should be positive: {large_rate}");
    assert!(large_rate > 20000.0, "Should be very large: {large_rate}");

    // Values should be finite
    assert!(small_p.is_finite());
    assert!(large_rate.is_finite());
}
