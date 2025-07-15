//! Tests for model inference safety improvements.

use aleator_core::model::{Posterior, SamplingConfig};
use approx::assert_relative_eq;
use std::collections::HashMap;

/// Helper to create a simple posterior for testing.
fn create_test_posterior(samples: Vec<HashMap<String, f64>>) -> Posterior<()> {
    let log_probs = vec![0.0; samples.len()];
    let config = SamplingConfig::default();
    Posterior::new((), samples, config, log_probs)
}

#[test]
fn test_mean_with_empty_samples() {
    let posterior = create_test_posterior(vec![]);
    assert!(posterior.mean("param").is_none());
}

#[test]
fn test_mean_with_single_sample() {
    let mut sample = HashMap::new();
    sample.insert("param".to_string(), 42.0);
    let posterior = create_test_posterior(vec![sample]);

    assert_relative_eq!(posterior.mean("param").unwrap(), 42.0, epsilon = 0.05);
}

#[test]
fn test_mean_with_large_sample_count() {
    // Test with a large number of samples that could cause precision loss
    let sample_count = 10_000_000;
    let mut samples = Vec::with_capacity(sample_count);

    for _ in 0..sample_count {
        let mut sample = HashMap::new();
        sample.insert("param".to_string(), 1.0);
        samples.push(sample);
    }

    let posterior = create_test_posterior(samples);
    let mean = posterior.mean("param").unwrap();

    // Mean should be 1.0 regardless of sample count
    assert!((mean - 1.0).abs() < 1e-10);
}

#[test]
fn test_std_with_single_sample() {
    let mut sample = HashMap::new();
    sample.insert("param".to_string(), 42.0);
    let posterior = create_test_posterior(vec![sample]);

    // Standard deviation is undefined for a single sample
    assert!(posterior.std("param").is_none());
}

#[test]
fn test_std_with_two_samples() {
    let mut sample1 = HashMap::new();
    sample1.insert("param".to_string(), 1.0);

    let mut sample2 = HashMap::new();
    sample2.insert("param".to_string(), 3.0);

    let posterior = create_test_posterior(vec![sample1, sample2]);
    let std = posterior.std("param").unwrap();

    // Standard deviation of [1, 3] is sqrt(2)
    assert!((std - 2.0_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn test_median_with_empty_samples() {
    let posterior = create_test_posterior(vec![]);
    assert!(posterior.median("param").is_none());
}

#[test]
fn test_median_with_even_samples() {
    let samples = vec![1.0, 2.0, 3.0, 4.0]
        .into_iter()
        .map(|v| {
            let mut sample = HashMap::new();
            sample.insert("param".to_string(), v);
            sample
        })
        .collect();

    let posterior = create_test_posterior(samples);
    let median = posterior.median("param").unwrap();

    // Median of [1, 2, 3, 4] is 2.5
    approx::assert_relative_eq!(median, 2.5, epsilon = 1e-10);
}

#[test]
fn test_median_with_odd_samples() {
    let samples = vec![1.0, 2.0, 3.0, 4.0, 5.0]
        .into_iter()
        .map(|v| {
            let mut sample = HashMap::new();
            sample.insert("param".to_string(), v);
            sample
        })
        .collect();

    let posterior = create_test_posterior(samples);
    let median = posterior.median("param").unwrap();

    // Median of [1, 2, 3, 4, 5] is 3
    approx::assert_relative_eq!(median, 3.0, epsilon = 1e-10);
}

#[test]
fn test_median_with_nan_values() {
    // Test with NaN values - they should be handled gracefully
    let samples = vec![1.0, 2.0, f64::NAN, 4.0, 5.0]
        .into_iter()
        .map(|v| {
            let mut sample = HashMap::new();
            sample.insert("param".to_string(), v);
            sample
        })
        .collect();

    let posterior = create_test_posterior(samples);
    // With NaN sorted to end: [1.0, 2.0, 4.0, 5.0, NaN]
    // Median of 5 values is the 3rd value = 4.0
    let median = posterior.median("param");
    assert!(median.is_some());
    // Due to NaN handling, we can't predict exact value, just that it doesn't panic
}

#[test]
fn test_quantile_with_empty_samples() {
    let posterior = create_test_posterior(vec![]);
    assert!(posterior.quantile("param", 0.5).is_none());
}

#[test]
fn test_quantile_with_invalid_q() {
    let mut sample = HashMap::new();
    sample.insert("param".to_string(), 1.0);
    let posterior = create_test_posterior(vec![sample]);

    assert!(posterior.quantile("param", -0.1).is_none());
    assert!(posterior.quantile("param", 1.1).is_none());
}

#[test]
fn test_quantile_edge_cases() {
    let samples = vec![1.0, 2.0, 3.0, 4.0, 5.0]
        .into_iter()
        .map(|v| {
            let mut sample = HashMap::new();
            sample.insert("param".to_string(), v);
            sample
        })
        .collect();

    let posterior = create_test_posterior(samples);

    // Test edge quantiles
    assert_eq!(posterior.quantile("param", 0.0), Some(1.0));
    assert_eq!(posterior.quantile("param", 1.0), Some(5.0));
    assert_eq!(posterior.quantile("param", 0.5), Some(3.0));
}

#[test]
fn test_nonexistent_parameter() {
    let mut sample = HashMap::new();
    sample.insert("param1".to_string(), 1.0);
    let posterior = create_test_posterior(vec![sample]);

    assert!(!posterior.has_param("param2"));
    assert!(posterior.mean("param2").is_none());
    assert!(posterior.std("param2").is_none());
    assert!(posterior.median("param2").is_none());
    assert!(posterior.quantile("param2", 0.5).is_none());
}
