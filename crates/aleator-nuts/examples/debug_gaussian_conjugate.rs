#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct GaussianModel {
    observations: Vec<f64>,
    prior_mean: f64,
    prior_std: f64,
    likelihood_std: f64,
}

impl Program<GradientContext> for GaussianModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Prior on mean
        let mu = ctx.sample("mu", &normal(self.prior_mean, self.prior_std))?;

        // Likelihood
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(
                format!("obs_{i}"),
                &normal(mu, Value::immediate(self.likelihood_std)),
                obs,
            )?;
        }

        Ok(())
    }
}

fn main() {
    println!("=== Debugging Gaussian Conjugate Model ===\n");

    // Same setup as test
    let observations = vec![1.0, 1.5, 2.0, 2.5, 3.0];
    let prior_mean = 0.0;
    let prior_std = 2.0;
    let likelihood_std = 1.0;

    // Analytical posterior
    let n = observations.len() as f64;
    let x_bar = observations.iter().sum::<f64>() / n;
    let prior_var = prior_std * prior_std;
    let likelihood_var = likelihood_std * likelihood_std;

    let posterior_var = 1.0 / (1.0 / prior_var + n / likelihood_var);
    let posterior_mean = posterior_var * (prior_mean / prior_var + n * x_bar / likelihood_var);
    let posterior_std = posterior_var.sqrt();

    println!("Data: mean={x_bar:.4}, n={n}");
    println!("Prior: N({prior_mean:.4}, {prior_std:.4}²)");
    println!("Likelihood std: {likelihood_std:.4}");
    println!("Analytical posterior: N({posterior_mean:.4}, {posterior_std:.4}²)\n");

    let model = GaussianModel {
        observations,
        prior_mean,
        prior_std,
        likelihood_std,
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

    // Print graph structure
    println!("Graph structure:");
    for (id, node) in &graph.nodes {
        println!("  Node {}: {:?}", id.0, node);
    }
    println!("\nNumber of parameters: {}\n", graph.num_parameters);

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test gradient at different points
    println!("Gradient analysis:");
    println!("{:^10} | {:^12} | {:^12} | {:^12}", "mu", "log_p", "grad", "expected");
    println!("{}", "-".repeat(58));

    for i in -10..=30 {
        let mu = f64::from(i) * 0.2; // Test from -2 to 6

        let (log_prob, gradient) = compiled.compute(&[mu]);

        // Manual gradient calculation
        // Prior: N(mu | 0, 2) => log p = -0.5 * mu²/4
        // Likelihood: Π N(xᵢ | mu, 1) => log p = -0.5 * Σ(xᵢ - mu)²
        // Total gradient: d/dmu = -mu/4 + Σ(xᵢ - mu) = -mu/4 + n*x_bar - n*mu
        //                       = -mu/4 + n*(x_bar - mu)

        let expected_grad = -mu / prior_var + n * (x_bar - mu) / likelihood_var;

        println!(
            "{:10.4} | {:12.4} | {:12.4} | {:12.4}",
            mu, log_prob, gradient[0], expected_grad
        );
    }

    println!("\nNote: Gradient should be 0 at posterior mean = {posterior_mean:.4}");

    // Verify gradient at posterior mean
    let (log_p_at_mean, grad_at_mean) = compiled.compute(&[posterior_mean]);
    println!("At posterior mean:");
    println!("  Log prob: {log_p_at_mean:.4}");
    println!("  Gradient: {:.4} (should be ≈ 0)", grad_at_mean[0]);

    // Test with finite differences
    let epsilon = 1e-6;
    let (log_p_plus, _) = compiled.compute(&[posterior_mean + epsilon]);
    let (log_p_minus, _) = compiled.compute(&[posterior_mean - epsilon]);
    let finite_diff = (log_p_plus - log_p_minus) / (2.0 * epsilon);
    println!("  Finite diff: {finite_diff:.4}");
}
