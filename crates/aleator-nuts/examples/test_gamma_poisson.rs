#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{gamma, normal};
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct GammaPoissonModel {
    observations: Vec<u32>,
    alpha_prior: f64,
    beta_prior: f64,
}

impl Program<GradientContext> for GammaPoissonModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Prior: λ ~ Gamma(α, β)
        let lambda = ctx.sample("lambda", &gamma(self.alpha_prior, self.beta_prior))?;

        // Likelihood: approximate Poisson with Normal for continuous autodiff
        // Poisson(λ) ≈ Normal(λ, √λ)
        let std = lambda.sqrt(None);
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(lambda, std), f64::from(obs))?;
        }

        Ok(())
    }
}

fn main() {
    // Test with same data as analytical_posterior_tests
    let observations = vec![3, 5, 4, 6, 4, 5, 3, 4];
    let model = GammaPoissonModel {
        observations: observations.clone(),
        alpha_prior: 2.0,
        beta_prior: 1.0,
    };

    // Record model
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();
    println!("Graph has {} parameters", graph.num_parameters);
    println!("Graph pattern: {:?}", graph.pattern);

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Analytical posterior: Gamma(α + Σxᵢ, β + n)
    let sum_x: u32 = observations.iter().sum();
    let n = observations.len() as f64;
    let alpha_post = 2.0 + f64::from(sum_x);
    let beta_post = 1.0 + n;
    let posterior_mean = alpha_post / beta_post;

    println!("\nAnalytical posterior: Gamma({alpha_post}, {beta_post})");
    println!("Posterior mean: {posterior_mean}");

    // Test at various unconstrained values
    for &x in &[-1.0, 0.0, 0.5, 1.0, 1.386] {
        // 1.386 ≈ log(4), the posterior mean
        let params = vec![x];
        let (log_prob, gradients) = compiled.compute(&params);

        let lambda = x.exp();
        println!("\nAt unconstrained x={x} (constrained lambda={lambda}):");
        println!("  Log prob: {log_prob}");
        println!("  Gradient: {gradients:?}");

        // Check gradient near posterior mode
        if (x - 1.386).abs() < 0.01 {
            println!("  (Near posterior mode - gradient should be close to 0)");
        }
    }

    // Run actual NUTS sampling
    println!("\n=== Running NUTS Sampling ===");
    use aleator_linalg::ParameterVector;
    use aleator_nuts::{NUTSAutodiffAdapter, NutsConfig, NutsSampler};

    let adapter = NUTSAutodiffAdapter::new(model, 1);
    let config = NutsConfig::default().with_warmup(500).with_samples(2000).with_seed(789);

    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");
    let initial = ParameterVector::from_slice(&[1.0]);

    let results = sampler.run(initial, 500, 2000, &adapter).expect("NUTS sampling failed");

    // Extract samples (these are in unconstrained space)
    let unconstrained_samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();

    // Transform to constrained space
    let constrained_samples: Vec<f64> = unconstrained_samples.iter().map(|&x| x.exp()).collect();

    let empirical_mean = constrained_samples.iter().sum::<f64>() / constrained_samples.len() as f64;
    let empirical_var = constrained_samples
        .iter()
        .map(|&x| (x - empirical_mean).powi(2))
        .sum::<f64>()
        / constrained_samples.len() as f64;
    let empirical_std = empirical_var.sqrt();

    println!("\nEmpirical statistics (constrained space):");
    println!("  Mean: {empirical_mean:.4}");
    println!("  Std:  {empirical_std:.4}");

    println!("\nExpected statistics:");
    println!("  Mean: {posterior_mean:.4}");
    println!("  Std:  {:.4}", (alpha_post / (beta_post * beta_post)).sqrt());

    println!("\nDifference:");
    println!("  Mean error: {:.4}", (empirical_mean - posterior_mean).abs());
}
