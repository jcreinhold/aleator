//! Test the newly added distributions in aleator-autodiff

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::api::distributions::*;
use aleator_autodiff::api::values::TrackedValue;
use approx::assert_relative_eq;
use fastrand::Rng;

#[test]
fn test_inverse_gamma() {
    let dist = inverse_gamma(2.0, 1.0);
    let mut rng = Rng::new();

    // Test sampling
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64() > 0.0);
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
    assert!(log_prob.as_f64().is_finite());
}

#[test]
fn test_half_cauchy() {
    let dist = half_cauchy(2.0);
    let mut rng = Rng::new();

    // Test sampling produces positive values
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64() >= 0.0);
    }

    // Test log_prob at 0 (should be highest)
    let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
    let log_prob_2 = dist.log_prob(TrackedValue::immediate(2.0));
    assert!(log_prob_0.as_f64() > log_prob_2.as_f64());

    // Test negative value gives -infinity
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_chi_square() {
    let dist = chi_square(4.0);
    let mut rng = Rng::new();

    // Test sampling
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64() >= 0.0);
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(2.0));
    assert!(log_prob.as_f64().is_finite());
}

#[test]
fn test_student_t() {
    let dist = student_t(5.0);
    let mut rng = Rng::new();

    // Test sampling
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64().is_finite());
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(0.0));
    assert!(log_prob.as_f64().is_finite());
}

#[test]
fn test_lognormal() {
    let dist = lognormal(0.0, 1.0);
    let mut rng = Rng::new();

    // Test sampling produces positive values
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64() > 0.0);
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
    assert!(log_prob.as_f64().is_finite());

    // Test negative value gives -infinity
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_laplace() {
    let dist = laplace(0.0, 1.0);
    let mut rng = Rng::new();

    // Test sampling
    for _ in 0..10 {
        let _sample = dist.sample(&mut rng);
    }

    // Test log_prob is highest at location
    let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
    let log_prob_2 = dist.log_prob(TrackedValue::immediate(2.0));
    assert!(log_prob_0.as_f64() > log_prob_2.as_f64());
}

#[test]
fn test_cauchy() {
    let dist = cauchy(0.0, 1.0);
    let mut rng = Rng::new();

    // Test sampling
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64().is_finite());
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(0.0));
    assert!(log_prob.as_f64().is_finite());
}

#[test]
fn test_logistic() {
    let dist = logistic(0.0, 1.0);
    let mut rng = Rng::new();

    // Test sampling
    for _ in 0..10 {
        let _sample = dist.sample(&mut rng);
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(0.0));
    assert!(log_prob.as_f64().is_finite());
}

#[test]
fn test_weibull() {
    let dist = weibull(2.0, 1.0);
    let mut rng = Rng::new();

    // Test sampling produces positive values
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64() >= 0.0);
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
    assert!(log_prob.as_f64().is_finite());

    // Test negative value gives -infinity
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_f_distribution() {
    let dist = f_distribution(5.0, 10.0);
    let mut rng = Rng::new();

    // Test sampling produces positive values
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64() > 0.0);
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
    assert!(log_prob.as_f64().is_finite());
}

#[test]
fn test_exponential() {
    let dist = exponential(2.0);
    let mut rng = Rng::new();

    // Test sampling produces positive values
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        assert!(sample.as_f64() >= 0.0);
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(0.5));
    assert!(log_prob.as_f64().is_finite());

    // Test negative value gives -infinity
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_binomial() {
    let dist = binomial(10.0, 0.3);
    let mut rng = Rng::new();

    // Test sampling produces valid counts
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        let value = sample.as_f64();
        assert!((0.0..=10.0).contains(&value));
        assert_relative_eq!(value, value.floor()); // Should be integer
    }

    // Test log_prob for valid value
    let log_prob = dist.log_prob(TrackedValue::immediate(3.0));
    assert!(log_prob.as_f64().is_finite());

    // Test invalid values
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(11.0)).as_f64(), f64::NEG_INFINITY);
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(3.5)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_geometric() {
    let dist = geometric(0.3);
    let mut rng = Rng::new();

    // Test sampling produces non-negative integers
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        let value = sample.as_f64();
        assert!(value >= 0.0);
        assert_relative_eq!(value, value.floor());
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(2.0));
    assert!(log_prob.as_f64().is_finite());

    // Test invalid values
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(2.5)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_discrete_uniform() {
    let dist = discrete_uniform(1.0, 6.0);
    let mut rng = Rng::new();

    // Test sampling produces integers in range
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        let value = sample.as_f64();
        assert!((1.0..=6.0).contains(&value));
        assert_relative_eq!(value, value.floor());
    }

    // Test log_prob - all values in range should have same probability
    let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
    let log_prob_3 = dist.log_prob(TrackedValue::immediate(3.0));
    let log_prob_6 = dist.log_prob(TrackedValue::immediate(6.0));

    assert_relative_eq!(log_prob_1.as_f64(), log_prob_3.as_f64());
    assert_relative_eq!(log_prob_3.as_f64(), log_prob_6.as_f64());

    // Test out of range
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(0.0)).as_f64(), f64::NEG_INFINITY);
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(7.0)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_negative_binomial() {
    let dist = negative_binomial(5.0, 0.3);
    let mut rng = Rng::new();

    // Test sampling produces non-negative integers
    for _ in 0..10 {
        let sample = dist.sample(&mut rng);
        let value = sample.as_f64();
        assert!(value >= 0.0);
        assert_relative_eq!(value, value.floor());
    }

    // Test log_prob
    let log_prob = dist.log_prob(TrackedValue::immediate(5.0));
    assert!(log_prob.as_f64().is_finite());

    // Test invalid values
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
    assert_relative_eq!(dist.log_prob(TrackedValue::immediate(5.5)).as_f64(), f64::NEG_INFINITY);
}

#[test]
fn test_distribution_info() {
    // Test that dist_info returns correct type names and parameters

    let inv_gamma = inverse_gamma(2.0, 3.0);
    let info = inv_gamma.dist_info();
    assert_eq!(info.type_name, "InverseGamma");
    assert_eq!(info.params.len(), 2);

    let hc = half_cauchy(1.5);
    let info = hc.dist_info();
    assert_eq!(info.type_name, "HalfCauchy");
    assert_eq!(info.params.len(), 1);

    let chi2 = chi_square(4.0);
    let info = chi2.dist_info();
    assert_eq!(info.type_name, "ChiSquare");
    assert_eq!(info.params.len(), 1);

    let t = student_t(3.0);
    let info = t.dist_info();
    assert_eq!(info.type_name, "StudentT");
    assert_eq!(info.params.len(), 1);

    let binom = binomial(10.0, 0.5);
    let info = binom.dist_info();
    assert_eq!(info.type_name, "Binomial");
    assert_eq!(info.params.len(), 2);
}
