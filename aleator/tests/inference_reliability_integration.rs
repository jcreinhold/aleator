//! Simplified integration tests for infrastructure & reliability use cases.
//!
//! These tests use simple numbers for easy verification of mathematical correctness.

#![allow(clippy::cast_precision_loss, clippy::cast_lossless, clippy::indexing_slicing)]

use aleator::context::Context;
use aleator::inference::{InferenceConfig, infer};
use aleator::{bernoulli, beta, gamma, normal, uniform};
use aleator_core::backend::{NativeBackend, TensorOps};
use approx::assert_relative_eq;

#[test]
fn test_simple_beta_bernoulli() {
    // Simple Beta-Bernoulli with clean numbers
    // Prior: Beta(1, 1) uniform
    // Data: 1 failure, 4 successes
    // Posterior: Beta(2, 5)
    // Mean: 2/7 ≈ 0.286

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let failure_rate = ctx.sample("failure_rate", &beta(ctx.backend(), 2.0, 5.0))?;
            Ok(failure_rate.as_scalar())
        },
        InferenceConfig::new(10000).with_seed(42),
    )
    .unwrap();

    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_relative_eq!(mean, 2.0 / 7.0, epsilon = 0.01);
}

#[test]
fn test_simple_exponential_timeout() {
    // Exponential distribution (Gamma with α=1)
    // Mean = 10ms, so rate = 0.1
    // P(X > 10) = e^(-1) ≈ 0.368

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let latency = ctx.sample("latency", &gamma(ctx.backend(), 1.0, 0.1))?;
            let timeout = 10.0;
            Ok(latency.as_scalar() > timeout)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let timeout_rate = result.samples.iter().filter(|&&x| x).count() as f64 / result.samples.len() as f64;

    assert_relative_eq!(timeout_rate, 0.368, epsilon = 0.02);
}

#[test]
fn test_simple_weighted_choice() {
    // Simple 3-way weighted choice
    // Weights: [1, 2, 1] → probabilities [0.25, 0.5, 0.25]

    let weights = [1.0, 2.0, 1.0];
    let total: f64 = weights.iter().sum();
    let probs: Vec<f64> = weights.iter().map(|w| w / total).collect();

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let u = ctx.sample("choice", &uniform(ctx.backend(), 0.0, 1.0))?;
            let u_val = u.as_scalar();
            let mut cumsum = 0.0;
            let mut choice = 0;

            for (i, &p) in probs.iter().enumerate() {
                cumsum += p;
                if u_val <= cumsum {
                    choice = i;
                    break;
                }
            }

            Ok(choice)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let mut counts = [0; 3];
    for &c in &result.samples {
        counts[c] += 1;
    }

    let total = result.samples.len() as f64;
    assert_relative_eq!(counts[0] as f64 / total, 0.25, epsilon = 0.02);
    assert_relative_eq!(counts[1] as f64 / total, 0.50, epsilon = 0.02);
    assert_relative_eq!(counts[2] as f64 / total, 0.25, epsilon = 0.02);
}

#[test]
fn test_simple_ab_test() {
    // Simple A/B test with very clear difference
    // A: 1 success in 99 trials → Beta(2, 99)
    // B: 10 successes in 90 trials → Beta(11, 91)
    // E[θ_A] = 2/101 ≈ 0.02
    // E[θ_B] = 11/102 ≈ 0.108

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let rate_a = ctx.sample("rate_a", &beta(ctx.backend(), 2.0, 99.0))?;
            let rate_b = ctx.sample("rate_b", &beta(ctx.backend(), 11.0, 91.0))?;

            let b_better = rate_b.as_scalar() > rate_a.as_scalar();
            Ok(b_better)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let prob_b_better = result.samples.iter().filter(|&&x| x).count() as f64 / result.samples.len() as f64;

    // B should be better with very high probability
    assert!(prob_b_better > 0.99);
}

#[test]
fn test_simple_redundancy() {
    // 2-out-of-3 system: at least 2 components must work
    // Component reliability: p = 0.9
    // System reliability = P(2 work) + P(3 work)
    //                   = 3*p²(1-p) + p³
    //                   = 3*0.81*0.1 + 0.729
    //                   = 0.243 + 0.729 = 0.972

    let p = 0.9;

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let mut working = 0;
            for i in 0..3 {
                let works = ctx.with_scope(&format!("component_{i}"), |ctx| {
                    ctx.sample("status", &bernoulli(ctx.backend(), p))
                })?;
                if works.as_scalar() > 0.5 {
                    working += 1;
                }
            }
            Ok(working >= 2)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let system_reliability = result.samples.iter().filter(|&&x| x).count() as f64 / result.samples.len() as f64;

    assert_relative_eq!(system_reliability, 0.972, epsilon = 0.005);
}

#[test]
fn test_simple_cascade_failure() {
    // Simple cascade failure model
    // Database: P(up) = 0.9
    // Service A: P(up|DB up) = 0.95, P(up|DB down) = 0.2
    // Service B: P(up|DB up) = 0.95, P(up|DB down) = 0.2
    //
    // P(both services down) = P(A down, B down)
    // = P(A down, B down|DB up)*P(DB up) + P(A down, B down|DB down)*P(DB down)
    // = 0.05*0.05*0.9 + 0.8*0.8*0.1
    // = 0.00225 + 0.064 = 0.06625

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let db_up = ctx.sample("db", &bernoulli(ctx.backend(), 0.9))?;

            let (svc_a_prob, svc_b_prob) = if db_up.as_scalar() > 0.5 {
                (0.95, 0.95)
            } else {
                (0.2, 0.2)
            };

            let svc_a_up = ctx.sample("svc_a", &bernoulli(ctx.backend(), svc_a_prob))?;
            let svc_b_up = ctx.sample("svc_b", &bernoulli(ctx.backend(), svc_b_prob))?;

            let both_down = svc_a_up.as_scalar() < 0.5 && svc_b_up.as_scalar() < 0.5;
            Ok(both_down)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let cascade_rate = result.samples.iter().filter(|&&x| x).count() as f64 / result.samples.len() as f64;

    assert_relative_eq!(cascade_rate, 0.06625, epsilon = 0.05);
}

#[test]
fn test_simple_spot_pricing() {
    // Exponential price distribution
    // Mean price = $0.10, so rate = 10
    // Threshold = $0.05 (half the mean)
    // P(price < 0.05) = 1 - e^(-10*0.05) = 1 - e^(-0.5) ≈ 0.393

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let price = ctx.sample("price", &gamma(ctx.backend(), 1.0, 10.0))?;
            let use_spot = price.as_scalar() < 0.05;
            Ok(use_spot)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let usage_rate = result.samples.iter().filter(|&&x| x).count() as f64 / result.samples.len() as f64;

    assert_relative_eq!(usage_rate, 0.393, epsilon = 0.05);
}

#[test]
fn test_simple_sla_violation() {
    // Simple capacity model
    // Load ~ Normal(100, 10²)
    // Capacity = 120 (fixed)
    // Violation if load > 120
    // P(violation) = P(Z > (120-100)/10) = P(Z > 2) ≈ 0.023

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let load = ctx.sample("load", &normal(ctx.backend(), 100.0, 10.0))?;
            let violated = load.as_scalar() > 120.0;
            Ok(violated)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let violation_rate = result.samples.iter().filter(|&&x| x).count() as f64 / result.samples.len() as f64;

    assert_relative_eq!(violation_rate, 0.023, epsilon = 0.005);
}
