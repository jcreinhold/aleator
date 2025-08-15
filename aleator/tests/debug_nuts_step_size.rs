//! Debug test for NUTS step size finder and Beta distribution issues.
//!
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::{bernoulli, beta, gamma, normal};
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{NutsConfig, NutsSampler};
use aleator_core::{ContextError, Program, auto, auto_indexed};

/// Simple Normal-Gamma model that should work fine.
#[derive(Clone)]
struct NormalGammaModel {
    data: Vec<f64>,
}

impl Program<GradientContext> for NormalGammaModel {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;
        let sigma = ctx.sample(auto(), &gamma(2.0, 2.0))?;

        for (i, &y) in self.data.iter().enumerate() {
            ctx.observe(auto_indexed(i), &normal(mu.clone(), sigma.clone()), y)?;
        }

        Ok(mu)
    }
}

/// Beta-Bernoulli model that gets stuck.
#[derive(Clone)]
struct BetaBernoulliModel {
    data: Vec<bool>,
}

impl Program<GradientContext> for BetaBernoulliModel {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        let theta = ctx.sample(auto(), &beta(2.0, 2.0))?;

        for (i, &y) in self.data.iter().enumerate() {
            ctx.observe(auto_indexed(i), &bernoulli(theta.clone()), if y { 1.0 } else { 0.0 })?;
        }

        Ok(theta)
    }
}

#[test]
fn test_normal_gamma_step_size() {
    println!("\n=== Testing Normal-Gamma Model ===");

    let model = NormalGammaModel {
        data: vec![1.2, 1.8, 2.1, 1.5, 2.3],
    };

    let adapter = NUTSAutodiffAdapter::new(model, 2); // mu and sigma

    let config = NutsConfig {
        initial_step_size: 0.1,
        max_tree_depth: 10,
        target_accept_prob: 0.8,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(2, config).expect("Failed to create sampler");

    let initial = ParameterVector::from_slice(&[0.0, 1.0]); // mu=0, sigma=1

    // Try just a few warmup steps to see if step size finder works
    let results = sampler.run(initial, 10, 10, &adapter);

    match results {
        Ok(res) => {
            println!("✓ Sampling successful");
            println!("  Final step size: {}", res.final_step_size);
            println!("  Divergences: {}", res.diagnostics.n_divergent);
            println!("  Mean accept prob: {:.3}", res.diagnostics.mean_accept_stat);
        }
        Err(e) => {
            println!("✗ Sampling failed: {e}");
            panic!("Normal-Gamma model should not fail");
        }
    }
}

#[test]
fn test_beta_bernoulli_step_size() {
    println!("\n=== Testing Beta-Bernoulli Model ===");

    // Simple data: 1 success, 1 failure
    let model = BetaBernoulliModel {
        data: vec![true, false],
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1); // just theta

    let config = NutsConfig {
        initial_step_size: 0.01, // Start small
        max_tree_depth: 10,
        target_accept_prob: 0.8,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let initial = ParameterVector::from_slice(&[0.5]); // theta=0.5

    // Try just a few warmup steps
    let results = sampler.run(initial, 10, 10, &adapter);

    match results {
        Ok(res) => {
            println!("✓ Sampling successful");
            println!("  Final step size: {}", res.final_step_size);
            println!("  Divergences: {}", res.diagnostics.n_divergent);
            println!("  Mean accept prob: {:.3}", res.diagnostics.mean_accept_stat);

            // Check if samples are stuck
            let samples: Vec<f64> = res.samples.iter().map(|s| s[0]).collect();
            let unique_count = samples
                .iter()
                .map(|&x| (x * 1_000_000.0).round() as i64)
                .collect::<std::collections::HashSet<_>>()
                .len();

            if unique_count < 5 {
                println!("⚠️  WARNING: Samples appear stuck! Only {unique_count} unique values");
                println!("  Sample values: {:?}", &samples[..5.min(samples.len())]);
            }
        }
        Err(e) => {
            println!("✗ Sampling failed: {e}");
            // This is expected to fail with step size issues
        }
    }
}

#[test]
fn test_beta_bernoulli_more_data() {
    println!("\n=== Testing Beta-Bernoulli with More Data ===");

    // More data: 7 successes, 3 failures
    let model = BetaBernoulliModel {
        data: vec![true, true, false, true, false, true, true, false, true, true],
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1); // just theta

    let config = NutsConfig {
        initial_step_size: 0.001, // Very small
        max_tree_depth: 10,
        target_accept_prob: 0.8,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    // Try different initial values
    let test_initials = vec![
        ("theta=0.1", vec![0.1]),
        ("theta=0.5", vec![0.5]),
        ("theta=0.9", vec![0.9]),
    ];

    for (name, init_vals) in test_initials {
        println!("\n  Testing with {name}");
        let initial = ParameterVector::from_slice(&init_vals);

        let results = sampler.run(initial, 5, 5, &adapter);

        match results {
            Ok(res) => {
                println!("    ✓ Success");

                let samples: Vec<f64> = res.samples.iter().map(|s| s[0]).collect();
                let unique_count = samples
                    .iter()
                    .map(|&x| (x * 1_000_000.0).round() as i64)
                    .collect::<std::collections::HashSet<_>>()
                    .len();

                if unique_count < 3 {
                    println!("    ⚠️  STUCK with {unique_count} unique values");
                    println!("    Values: {samples:?}");
                }
            }
            Err(e) => {
                println!("    ✗ Failed: {e}");
            }
        }
    }
}

#[test]
fn test_step_size_finder_directly() {
    use aleator::linalg::CovarianceMatrix;
    use aleator::nuts::HamiltonianState;
    use aleator::nuts::step_size_finder::find_reasonable_step_size;
    use fastrand::Rng;

    println!("\n=== Testing Step Size Finder Directly ===");

    // Test with Beta-Bernoulli model
    let model = BetaBernoulliModel {
        data: vec![true, true, false, true, false, true, true, false, true, true],
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1);
    let mass_matrix = CovarianceMatrix::identity(1);

    // Create initial state at theta=0.5
    let initial_position = ParameterVector::from_slice(&[0.5]);
    let mut rng = Rng::with_seed(42);

    let initial_state = HamiltonianState::new(initial_position, &adapter, &mass_matrix, &mut rng)
        .expect("Failed to create initial state");

    println!("Initial state:");
    println!("  Position: {:?}", initial_state.position.as_slice());
    println!("  Momentum: {:?}", initial_state.momentum.as_slice());
    println!("  Log prob: {}", initial_state.log_prob);
    println!("  Energy: {}", initial_state.energy);

    // Try to find reasonable step size
    let result = find_reasonable_step_size(&initial_state, &adapter, &mass_matrix, Some(0.01));

    match result {
        Ok(step_size) => {
            println!("✓ Found step size: {step_size}");

            if step_size > 100.0 {
                println!("⚠️  WARNING: Step size is very large!");
            }
        }
        Err(e) => {
            println!("✗ Step size finder failed: {e}");
            // This is where we expect to see the "step size grew too large" error
        }
    }
}

fn main() {
    // Run tests manually
    test_normal_gamma_step_size();
    test_beta_bernoulli_step_size();
    test_beta_bernoulli_more_data();
    test_step_size_finder_directly();
}
