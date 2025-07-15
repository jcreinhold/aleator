//! Integration tests for the inference API.

#![allow(clippy::cast_precision_loss)]

use aleator::{bernoulli, inference::forward_sample, normal};
use approx::assert_relative_eq;
use rand::rng;

#[test]
fn test_forward_sampling_basic() {
    let result = forward_sample(rng(), 100, |exec| {
        let x = exec.sample("x", &normal(0.0, 1.0))?;
        Ok(x)
    })
    .unwrap();

    assert_eq!(result.samples.len(), 100);
    assert_eq!(result.stats.num_accepted, 100);
    assert_eq!(result.stats.num_rejected, 0);
    assert!(result.stats.mean_log_prob.is_some());
}

#[test]
fn test_forward_sampling_with_observation() {
    let result = forward_sample(rng(), 50, |exec| {
        let x = exec.sample("x", &normal(0.0, 1.0))?;
        exec.observe("obs", &normal(x, 0.1), 0.5)?;
        Ok(x)
    })
    .unwrap();

    assert_eq!(result.samples.len(), 50);

    // Check that observations are recorded
    let trace = &result.samples.first().expect("Expected at least one sample").1;
    let obs_site = trace.get(&"obs".into()).unwrap();
    assert!(obs_site.is_observed());
    assert_relative_eq!(obs_site.value, 0.5);
}

#[test]
fn test_mixture_model() {
    let result = forward_sample(rng(), 1000, |exec| {
        let coin = exec.sample("coin", &bernoulli(0.3))?;
        let x = if coin > 0.5 {
            exec.sample("x", &normal(5.0, 1.0))?
        } else {
            exec.sample("x", &normal(-5.0, 1.0))?
        };
        Ok(x)
    })
    .unwrap();

    assert_eq!(result.samples.len(), 1000);

    // Check bimodal distribution
    let positive_count = result.samples.iter().filter(|(x, _)| *x > 0.0).count();

    let proportion = positive_count as f64 / result.samples.len() as f64;
    // Should be approximately 0.3 with some tolerance
    assert!((proportion - 0.3).abs() < 0.1);
}

#[test]
fn test_hierarchical_model() {
    let result = forward_sample(rng(), 100, |exec| {
        exec.enter_context("model");

        let global_mean = exec.sample("mean", &normal(0.0, 10.0))?;

        exec.enter_context("groups");
        let mut group_values = Vec::new();

        for i in 0..3 {
            exec.enter_context(&i.to_string());
            let value = exec.sample("value", &normal(global_mean, 2.0))?;
            group_values.push(value);
            exec.exit_context();
        }

        exec.exit_context(); // groups
        exec.exit_context(); // model

        Ok(group_values.into_iter().sum::<f64>() / 3.0)
    })
    .unwrap();

    assert_eq!(result.samples.len(), 100);

    // Check hierarchical addresses exist
    let trace = &result.samples.first().expect("Expected at least one sample").1;
    assert!(trace.contains(&"model.mean".into()));
    assert!(trace.contains(&"model.groups.0.value".into()));
    assert!(trace.contains(&"model.groups.1.value".into()));
    assert!(trace.contains(&"model.groups.2.value".into()));
}

#[test]
fn test_rejection_limit() {
    use aleator::inference::InferenceConfig;
    use aleator::inference::{ForwardSampler, Inference};
    use aleator::program::ProgramError;

    let config = InferenceConfig::new(10).with_max_rejections(Some(5));

    let mut sampler = ForwardSampler::new();

    // Program that always fails
    let result = sampler.infer(
        rng(),
        |_exec| Err::<f64, _>(ProgramError::Execution("Always fails".to_string())),
        config,
    );

    assert!(result.is_err());
}
