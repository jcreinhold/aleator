//! Integration tests for the inference API.

#![allow(clippy::cast_precision_loss)]

use aleator::context::Context;
use aleator::inference::{InferenceConfig, infer};
use aleator::scalar::{Scalar, SimpleScalar};
use aleator::{bernoulli, normal};
use approx::assert_relative_eq;

#[test]
fn test_forward_sampling_basic() {
    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        InferenceConfig::new(100),
    )
    .unwrap();

    assert_eq!(result.samples.len(), 100);
    assert_eq!(result.effective_samples, 100);
    assert!(result.diagnostics.mean_log_prob.is_some());
}

#[test]
fn test_forward_sampling_with_observation() {
    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            ctx.observe("obs", &normal(x.to_f64(), 0.1), 0.5)?;
            Ok(x.to_f64())
        },
        InferenceConfig::new(50),
    )
    .unwrap();

    assert_eq!(result.samples.len(), 50);
}

#[test]
fn test_mixture_model() {
    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            let coin = ctx.sample("coin", &bernoulli(0.3))?;
            let x = if coin.to_f64() > 0.5 {
                ctx.sample("x", &normal(5.0, 1.0))?
            } else {
                ctx.sample("x", &normal(-5.0, 1.0))?
            };
            Ok(x.to_f64())
        },
        InferenceConfig::new(1000).with_seed(42),
    )
    .unwrap();

    assert_eq!(result.samples.len(), 1000);

    // Check bimodal distribution
    let positive_count = result.samples.iter().filter(|x| **x > 0.0).count();

    let proportion = positive_count as f64 / result.samples.len() as f64;
    // Should be approximately 0.3 with some tolerance
    assert!((proportion - 0.3).abs() < 0.1);
}

#[test]
fn test_hierarchical_model() {
    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            ctx.with_scope("model", |ctx| {
                let global_mean = ctx.sample("mean", &normal(0.0, 10.0))?;

                ctx.with_scope("groups", |ctx| {
                    let mut group_values = Vec::new();

                    for i in 0..3 {
                        let value = ctx.with_scope(&i.to_string(), |ctx| {
                            ctx.sample("value", &normal(global_mean.to_f64(), 2.0))
                        })?;
                        group_values.push(value.to_f64());
                    }

                    Ok(group_values.into_iter().sum::<f64>() / 3.0)
                })
            })
        },
        InferenceConfig::new(100),
    )
    .unwrap();

    assert_eq!(result.samples.len(), 100);
}

#[test]
fn test_deterministic_with_seed() {
    let config = InferenceConfig::new(10).with_seed(12345);

    let result1 = infer(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        config.clone(),
    )
    .unwrap();

    let result2 = infer(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        config,
    )
    .unwrap();

    // Results should be identical with same seed
    assert_eq!(result1.samples.len(), result2.samples.len());
    for (s1, s2) in result1.samples.iter().zip(result2.samples.iter()) {
        assert_relative_eq!(s1, s2);
    }
}

#[test]
fn test_validation_zero_samples() {
    let config = InferenceConfig::new(0);
    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        config,
    );

    assert!(result.is_err());
}
