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

        // Likelihood: approximate Poisson with Normal
        // Poisson(λ) ≈ N(λ, √λ)
        let std = lambda.sqrt(None);
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(lambda, std), f64::from(obs))?;
        }

        Ok(())
    }
}

fn main() {
    println!("=== Debugging Gamma-Poisson Model ===\n");

    // Same setup as test
    let observations = vec![3, 5, 4, 6, 4, 5, 3, 4];
    let alpha_prior = 2.0;
    let beta_prior = 1.0;

    // Analytical posterior: Gamma(α + Σxᵢ, β + n)
    let sum_x: u32 = observations.iter().sum();
    let n = observations.len() as f64;
    let alpha_post = alpha_prior + f64::from(sum_x);
    let beta_post = beta_prior + n;
    let posterior_mean = alpha_post / beta_post;
    let posterior_std = (alpha_post / (beta_post * beta_post)).sqrt();

    println!("Analytical posterior: Gamma({alpha_post:.1}, {beta_post:.1})");
    println!("  Mean: {posterior_mean:.4}");
    println!("  Std:  {posterior_std:.4}\n");

    let model = GammaPoissonModel {
        observations: observations.clone(),
        alpha_prior,
        beta_prior,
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
    println!(
        "Graph has {} nodes, {} parameters",
        graph.nodes.len(),
        graph.num_parameters
    );

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test at different points
    let test_points = vec![
        (0.0, "exp(0) = 1.0"),
        (1.0, "exp(1) ≈ 2.718"),
        (4.0_f64.ln(), "exp(ln(4)) = 4.0 (posterior mean)"),
    ];

    for (unconstrained, description) in test_points {
        println!("\nTesting at unconstrained = {unconstrained:.4} ({description})");
        let constrained = compiled.transform_to_constrained(&[unconstrained]);
        println!("  Constrained λ = {:.4}", constrained[0]);

        let (log_prob, gradient) = compiled.compute(&[unconstrained]);
        println!("  Log prob: {log_prob:.4}");
        println!("  Gradient: {:.4}", gradient[0]);

        // Manual calculation for verification
        let lambda = constrained[0];

        // Log prior: Gamma(α, β)
        let log_prior = (alpha_prior - 1.0).mul_add(lambda.ln(), -(beta_prior * lambda));

        // Log likelihood: Σ Normal(obs | λ, √λ)
        let std = lambda.sqrt();
        let mut log_lik = 0.0;
        for &obs in &observations {
            let obs_f = f64::from(obs);
            let diff = obs_f - lambda;
            log_lik += -0.5 * (diff * diff) / (lambda) - std.ln();
        }

        // Log Jacobian for exp transform
        let log_jacobian = unconstrained; // d/dx exp(x) = exp(x), so log|J| = x

        let expected_log_prob = log_prior + log_lik + log_jacobian;
        println!(
            "  Expected log prob: {expected_log_prob:.4} (prior={log_prior:.4}, lik={log_lik:.4}, jacobian={log_jacobian:.4})"
        );

        // Gradient calculation (simplified, actual is more complex)
        // This is just to check order of magnitude
        let d_prior_d_lambda = (alpha_prior - 1.0) / lambda - beta_prior;
        let d_lambda_d_unconstrained = lambda; // d/dx of exp(x) = exp(x)

        println!("  Components: d_prior/d_λ={d_prior_d_lambda:.4}, d_λ/d_x={d_lambda_d_unconstrained:.4}");
    }
}
