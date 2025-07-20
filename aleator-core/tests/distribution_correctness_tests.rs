//! Comprehensive tests for distribution correctness and consistency
//!
//! These tests validate that distributions behave correctly with the
//! unified tensor backend and maintain statistical properties.

use aleator_core::backend::{ComputeBackend, NativeBackend};
use aleator_core::distributions::*;
use approx::assert_relative_eq;
use rand::{thread_rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Test distribution statistical properties with many samples
fn test_distribution_properties<D, B>(
    dist: &D,
    backend: &B,
    expected_mean: f64,
    expected_var: f64,
    name: &str,
) where
    D: Distribution<B>,
    B: ComputeBackend,
{
    println!("Testing distribution properties for: {}", name);
    
    let mut rng = ChaCha8Rng::seed_from_u64(42); // Deterministic for testing
    
    // Sample many values
    let n_samples = 100_000;
    let samples: Vec<f64> = (0..n_samples)
        .map(|_| dist.sample(&mut rng).as_scalar())
        .collect();
    
    // Calculate sample statistics
    let sample_mean = samples.iter().sum::<f64>() / n_samples as f64;
    let sample_var = samples
        .iter()
        .map(|x| (x - sample_mean).powi(2))
        .sum::<f64>() / (n_samples - 1) as f64;
    
    // Test mean and variance within tolerance
    let mean_tolerance = 3.0 * (expected_var / n_samples as f64).sqrt(); // 3-sigma
    let var_tolerance = 0.05 * expected_var.max(0.01); // 5% tolerance, minimum 0.01
    
    assert!(
        (sample_mean - expected_mean).abs() < mean_tolerance,
        "Mean test failed for {}: expected {}, got {}, tolerance {}",
        name, expected_mean, sample_mean, mean_tolerance
    );
    
    assert!(
        (sample_var - expected_var).abs() < var_tolerance,
        "Variance test failed for {}: expected {}, got {}, tolerance {}",
        name, expected_var, sample_var, var_tolerance
    );
    
    println!("✓ Distribution properties validated for: {}", name);
}

#[test]
fn test_normal_distribution() {
    let backend = NativeBackend::<f64>::new();
    
    // Standard normal
    let std_normal = normal(&backend, 0.0, 1.0);
    test_distribution_properties(&std_normal, &backend, 0.0, 1.0, "Standard Normal");
    
    // Custom normal
    let custom_normal = normal(&backend, 5.0, 2.0);
    test_distribution_properties(&custom_normal, &backend, 5.0, 4.0, "Normal(5,2)");
}

#[test]
fn test_beta_distribution() {
    let backend = NativeBackend::<f64>::new();
    
    // Beta(2, 5) has mean = 2/(2+5) = 2/7, var = (2*5)/((2+5)²*(2+5+1)) = 10/392
    let beta_dist = beta(&backend, 2.0, 5.0);
    let expected_mean = 2.0 / 7.0;
    let expected_var = (2.0 * 5.0) / (49.0 * 8.0);
    
    test_distribution_properties(&beta_dist, &backend, expected_mean, expected_var, "Beta(2,5)");
}

#[test]
fn test_gamma_distribution() {
    let backend = NativeBackend::<f64>::new();
    
    // Gamma(2, 1) has mean = shape/rate = 2/1 = 2, var = shape/rate² = 2/1² = 2  
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    test_distribution_properties(&gamma_dist, &backend, 2.0, 2.0, "Gamma(2,1)");
}

#[test]
fn test_uniform_distribution() {
    let backend = NativeBackend::<f64>::new();
    
    // Uniform(0, 1) has mean = (a+b)/2 = 0.5, var = (b-a)²/12 = 1/12
    let uniform_dist = uniform(&backend, 0.0, 1.0);
    test_distribution_properties(&uniform_dist, &backend, 0.5, 1.0/12.0, "Uniform(0,1)");
    
    // Uniform(-2, 3) has mean = 0.5, var = 25/12
    let uniform_custom = uniform(&backend, -2.0, 3.0);
    test_distribution_properties(&uniform_custom, &backend, 0.5, 25.0/12.0, "Uniform(-2,3)");
}

#[test]
fn test_bernoulli_distribution() {
    let backend = NativeBackend::<f64>::new();
    
    // Bernoulli(0.3) has mean = p = 0.3, var = p(1-p) = 0.3 * 0.7 = 0.21
    let bernoulli_dist = bernoulli(&backend, 0.3);
    test_distribution_properties(&bernoulli_dist, &backend, 0.3, 0.21, "Bernoulli(0.3)");
    
    // Test fair coin
    let fair_coin_dist = fair_coin(&backend);
    test_distribution_properties(&fair_coin_dist, &backend, 0.5, 0.25, "Fair Coin");
}

#[test]
fn test_categorical_distribution() {
    let backend = NativeBackend::<f64>::new();
    
    // Categorical with probabilities [0.1, 0.2, 0.3, 0.4]
    // Mean = 0*0.1 + 1*0.2 + 2*0.3 + 3*0.4 = 2.0
    // Var = E[X²] - E[X]² where E[X²] = 0²*0.1 + 1²*0.2 + 2²*0.3 + 3²*0.4 = 5.4
    let cat_dist = categorical(&backend, vec![0.1, 0.2, 0.3, 0.4]);
    let expected_mean = 0.0*0.1 + 1.0*0.2 + 2.0*0.3 + 3.0*0.4;
    let expected_second_moment = 0.0*0.1 + 1.0*0.2 + 4.0*0.3 + 9.0*0.4;
    let expected_var = expected_second_moment - expected_mean.powi(2);
    
    test_distribution_properties(&cat_dist, &backend, expected_mean, expected_var, "Categorical([0.1,0.2,0.3,0.4])");
    
    // Test uniform categorical
    let uniform_cat = uniform_categorical(&backend, 4);
    test_distribution_properties(&uniform_cat, &backend, 1.5, 1.25, "UniformCategorical(4)");
}

#[test]
fn test_distribution_log_prob_accuracy() {
    let backend = NativeBackend::<f64>::new();
    
    // Test Normal log probability
    let normal_dist = normal(&backend, 0.0, 1.0);
    let zero = backend.scalar(0.0);
    let log_prob_0 = normal_dist.log_prob(&zero);
    let expected = -0.5 * (2.0 * std::f64::consts::PI).ln();
    assert_relative_eq!(log_prob_0.as_scalar(), expected, epsilon = 1e-12);
    
    // Test beta log probability
    let beta_dist = beta(&backend, 2.0, 3.0);
    let half = backend.scalar(0.5);
    let log_prob_half = beta_dist.log_prob(&half);
    // Beta(2,3) PDF at 0.5 = B(2,3) * 0.5^(2-1) * (1-0.5)^(3-1) = 12 * 0.5 * 0.25 = 1.5
    // log(1.5) ≈ 0.4054651
    assert_relative_eq!(log_prob_half.as_scalar(), 1.5_f64.ln(), epsilon = 1e-10);
    
    // Test gamma log probability  
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    let one = backend.scalar(1.0);
    let log_prob_1 = gamma_dist.log_prob(&one);
    // Gamma(2,1) PDF at 1 = (1^1 * e^(-1)) / Γ(2) = e^(-1) / 1 = e^(-1)
    assert_relative_eq!(log_prob_1.as_scalar(), -1.0, epsilon = 1e-10);
}

#[test]
fn test_parameter_validation() {
    let backend = NativeBackend::<f64>::new();
    
    // Test that invalid parameters cause panics
    
    // Normal with negative std
    std::panic::catch_unwind(|| {
        normal(&backend, 0.0, -1.0);
    }).expect_err("Should panic with negative std");
    
    // Beta with non-positive parameters
    std::panic::catch_unwind(|| {
        beta(&backend, 0.0, 1.0);
    }).expect_err("Should panic with zero alpha");
    
    std::panic::catch_unwind(|| {
        beta(&backend, 1.0, -1.0);
    }).expect_err("Should panic with negative beta");
    
    // Gamma with non-positive parameters
    std::panic::catch_unwind(|| {
        gamma(&backend, 0.0, 1.0);
    }).expect_err("Should panic with zero shape");
    
    std::panic::catch_unwind(|| {
        gamma(&backend, 1.0, 0.0);
    }).expect_err("Should panic with zero rate");
    
    // Uniform with invalid range
    std::panic::catch_unwind(|| {
        uniform(&backend, 1.0, 1.0);
    }).expect_err("Should panic with equal min/max");
    
    std::panic::catch_unwind(|| {
        uniform(&backend, 2.0, 1.0);
    }).expect_err("Should panic with min > max");
    
    // Bernoulli with invalid probability
    std::panic::catch_unwind(|| {
        bernoulli(&backend, -0.1);
    }).expect_err("Should panic with negative probability");
    
    std::panic::catch_unwind(|| {
        bernoulli(&backend, 1.1);
    }).expect_err("Should panic with probability > 1");
}

#[test]
fn test_distribution_consistency() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    
    // Test that the same distribution with same parameters gives same results
    let normal1 = normal(&backend, 5.0, 2.0);
    let normal2 = normal(&backend, 5.0, 2.0);
    
    let mut rng1 = ChaCha8Rng::seed_from_u64(999);
    let mut rng2 = ChaCha8Rng::seed_from_u64(999);
    
    let sample1 = normal1.sample(&mut rng1);
    let sample2 = normal2.sample(&mut rng2);
    assert_eq!(sample1.as_scalar(), sample2.as_scalar());
    
    // Test log prob consistency
    let test_value = backend.scalar(3.0);
    let log_prob1 = normal1.log_prob(&test_value);
    let log_prob2 = normal2.log_prob(&test_value);
    assert_eq!(log_prob1.as_scalar(), log_prob2.as_scalar());
}

#[test]
fn test_distribution_support() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    // Test that samples fall within expected support
    
    // Uniform[0, 1] should always be in [0, 1)
    let uniform_dist = uniform(&backend, 0.0, 1.0);
    for _ in 0..1000 {
        let sample = uniform_dist.sample(&mut rng).as_scalar();
        assert!(sample >= 0.0 && sample < 1.0, "Uniform sample {} out of range", sample);
    }
    
    // Beta should always be in [0, 1]
    let beta_dist = beta(&backend, 2.0, 3.0);
    for _ in 0..1000 {
        let sample = beta_dist.sample(&mut rng).as_scalar();
        assert!(sample >= 0.0 && sample <= 1.0, "Beta sample {} out of range", sample);
    }
    
    // Gamma should always be positive
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    for _ in 0..1000 {
        let sample = gamma_dist.sample(&mut rng).as_scalar();
        assert!(sample > 0.0, "Gamma sample {} should be positive", sample);
    }
    
    // Bernoulli should only be 0 or 1
    let bernoulli_dist = bernoulli(&backend, 0.3);
    for _ in 0..1000 {
        let sample = bernoulli_dist.sample(&mut rng).as_scalar();
        assert!(sample == 0.0 || sample == 1.0, "Bernoulli sample {} should be 0 or 1", sample);
    }
    
    // Categorical should be integers in [0, n)
    let cat_dist = categorical(&backend, vec![0.2, 0.3, 0.5]);
    for _ in 0..1000 {
        let sample = cat_dist.sample(&mut rng).as_scalar();
        let rounded = sample.round();
        assert!(rounded >= 0.0 && rounded < 3.0, "Categorical sample {} out of range", sample);
        assert!((sample - rounded).abs() < 1e-10, "Categorical sample {} should be integer", sample);
    }
}

#[test]
fn test_edge_case_parameters() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    // Test distributions with extreme but valid parameters
    
    // Very small std for normal
    let tight_normal = normal(&backend, 0.0, 1e-6);
    let sample = tight_normal.sample(&mut rng).as_scalar();
    assert!(sample.abs() < 1e-3, "Tight normal sample should be close to mean");
    
    // Very large std for normal
    let wide_normal = normal(&backend, 0.0, 1e6);
    let _sample = wide_normal.sample(&mut rng); // Should not panic
    
    // Beta with very small parameters (approaching uniform)
    let weak_beta = beta(&backend, 1e-3, 1e-3);
    let _sample = weak_beta.sample(&mut rng); // Should not panic
    
    // Gamma with large shape (approaching normal)
    let large_gamma = gamma(&backend, 100.0, 1.0);
    let _sample = large_gamma.sample(&mut rng); // Should not panic
    
    // Bernoulli with extreme probabilities
    let rare_event = bernoulli(&backend, 1e-6);
    let sure_event = bernoulli(&backend, 1.0 - 1e-6);
    let _sample1 = rare_event.sample(&mut rng);
    let _sample2 = sure_event.sample(&mut rng);
}

#[test]
fn test_log_prob_edge_cases() {
    let backend = NativeBackend::<f64>::new();
    
    // Test log prob at distribution boundaries and special points
    
    // Normal at extreme values
    let normal_dist = normal(&backend, 0.0, 1.0);
    let large_val = backend.scalar(10.0);
    let log_prob_large = normal_dist.log_prob(&large_val);
    assert!(log_prob_large.as_scalar().is_finite());
    assert!(log_prob_large.as_scalar() < -20.0); // Should be very negative
    
    // Beta at boundaries
    let beta_dist = beta(&backend, 2.0, 2.0);
    let zero = backend.scalar(0.0);
    let one = backend.scalar(1.0);
    let log_prob_0 = beta_dist.log_prob(&zero);
    let log_prob_1 = beta_dist.log_prob(&one);
    // For Beta(2,2), f(0) = f(1) = 0, so log_prob should be -∞
    assert!(log_prob_0.as_scalar().is_infinite() && log_prob_0.as_scalar().is_sign_negative());
    assert!(log_prob_1.as_scalar().is_infinite() && log_prob_1.as_scalar().is_sign_negative());
    
    // Gamma at zero
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    let zero = backend.scalar(0.0);
    let log_prob_0_gamma = gamma_dist.log_prob(&zero);
    assert!(log_prob_0_gamma.as_scalar().is_infinite() && log_prob_0_gamma.as_scalar().is_sign_negative());
    
    // Uniform outside support
    let uniform_dist = uniform(&backend, 0.0, 1.0);
    let outside = backend.scalar(1.5);
    let log_prob_outside = uniform_dist.log_prob(&outside);
    assert!(log_prob_outside.as_scalar().is_infinite() && log_prob_outside.as_scalar().is_sign_negative());
}

#[test]
fn test_sample_n_functionality() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    let normal_dist = normal(&backend, 0.0, 1.0);
    
    // Test sample_n produces correct number of samples
    let samples = normal_dist.sample_n(&mut rng, 100);
    assert_eq!(samples.len(), 100);
    
    // All samples should be scalars
    for sample in &samples {
        assert!(sample.is_scalar());
        assert!(sample.as_scalar().is_finite());
    }
    
    // Test with zero samples
    let empty_samples = normal_dist.sample_n(&mut rng, 0);
    assert_eq!(empty_samples.len(), 0);
}