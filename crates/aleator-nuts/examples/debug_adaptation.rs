#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::normal;
use aleator_core::{ContextError, Program};
use aleator_linalg::ParameterVector;
use aleator_nuts::{LogProbabilityModel, NutsConfig, NutsSampler, integration::NUTSAutodiffAdapter};

#[derive(Clone)]
struct SimpleGaussian;

impl Program<GradientContext> for SimpleGaussian {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Standard normal for simplicity
        ctx.sample("x", &normal(0.0, 1.0))?;
        Ok(())
    }
}

fn main() {
    println!("=== Debugging NUTS Adaptation ===\n");

    let adapter = NUTSAutodiffAdapter::new(SimpleGaussian, 1);

    // Run NUTS manually to get access to intermediate diagnostics
    let config = NutsConfig::default().with_warmup(1000).with_samples(1000).with_seed(42);

    let initial = ParameterVector::from_slice(&[0.0]);

    println!("Testing log probability and gradient:");
    let (log_p, grad) = adapter.log_prob_and_gradient(&initial).unwrap();
    println!("  At x=0: log_p={:.6}, grad={:.6}", log_p, grad[0]);

    let pos1 = ParameterVector::from_slice(&[1.0]);
    let (log_p1, grad1) = adapter.log_prob_and_gradient(&pos1).unwrap();
    println!("  At x=1: log_p={:.6}, grad={:.6}", log_p1, grad1[0]);

    let pos2 = ParameterVector::from_slice(&[-1.0]);
    let (log_p2, grad2) = adapter.log_prob_and_gradient(&pos2).unwrap();
    println!("  At x=-1: log_p={:.6}, grad={:.6}", log_p2, grad2[0]);

    println!("\nRunning NUTS sampling...");

    let mut sampler = NutsSampler::new(1, config).unwrap();
    let results = sampler.run(initial.clone(), 1000, 1000, &adapter).unwrap();

    println!("\nFinal diagnostics:");
    println!("  Step size: {:.6}", results.final_step_size);
    println!("  Accept rate: {:.2}%", results.diagnostics.mean_accept_stat * 100.0);
    println!("  Mean tree depth: {:.2}", results.diagnostics.mean_tree_depth);
    println!("  Divergences: {}", results.diagnostics.n_divergent);

    // Check sample statistics
    let samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
    let std = var.sqrt();

    println!("\nSample statistics:");
    println!("  Mean: {mean:.6} (expected: 0.0)");
    println!("  Std:  {std:.6} (expected: 1.0)");

    // Check for potential issues
    if results.diagnostics.n_divergent > 0 {
        println!(
            "\n⚠️  WARNING: {} divergent transitions detected!",
            results.diagnostics.n_divergent
        );
    }

    if results.diagnostics.mean_accept_stat < 0.5 {
        println!(
            "\n⚠️  WARNING: Low acceptance rate ({:.1}%)",
            results.diagnostics.mean_accept_stat * 100.0
        );
    }

    if !(0.8..=1.2).contains(&std) {
        println!("\n⚠️  WARNING: Standard deviation far from expected (got {std:.3}, expected 1.0)");
    }

    if mean.abs() > 0.1 {
        println!("\n⚠️  WARNING: Mean far from expected (got {mean:.3}, expected 0.0)");
    }

    println!("\n=== Testing with different random seeds ===\n");

    let seeds = vec![42, 123, 789, 999, 1337];

    println!("{:^6} | {:^10} | {:^10} | {:^12}", "Seed", "Mean", "Std", "Accept %");
    println!("{}", "-".repeat(46));

    for seed in seeds {
        let config = NutsConfig::default()
            .with_warmup(1000)
            .with_samples(1000)
            .with_seed(seed);

        let mut sampler = NutsSampler::new(1, config).unwrap();
        let results = sampler.run(initial.clone(), 1000, 1000, &adapter).unwrap();

        let samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
        let std = var.sqrt();

        println!(
            "{:^6} | {:10.4} | {:10.4} | {:12.2}%",
            seed,
            mean,
            std,
            results.diagnostics.mean_accept_stat * 100.0
        );
    }
}
