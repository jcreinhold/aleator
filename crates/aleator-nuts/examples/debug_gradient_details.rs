#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{gamma, normal};
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};

// Simplified model with just one observation for easier debugging
#[derive(Clone)]
struct SimpleGammaPoisson {
    observation: f64,
}

impl Program<GradientContext> for SimpleGammaPoisson {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Prior: λ ~ Gamma(2, 1)
        let lambda = ctx.sample("lambda", &gamma(2.0, 1.0))?;

        // Single observation with Normal approximation
        // Poisson(λ) ≈ N(λ, √λ)
        let std = lambda.sqrt(None);
        ctx.observe("obs", &normal(lambda, std), self.observation)?;

        Ok(())
    }
}

fn main() {
    println!("=== Debugging Gradient Computation ===\n");

    // Test with single observation = 4
    let model = SimpleGammaPoisson { observation: 4.0 };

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
    println!();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test gradient at different points
    println!("Gradient analysis:");
    println!(
        "{:^12} | {:^8} | {:^12} | {:^12} | {:^12}",
        "u", "λ", "log_p", "grad", "expected_grad"
    );
    println!("{}", "-".repeat(72));

    for i in -10..=20 {
        let u = f64::from(i) * 0.2; // Test from -2 to 4
        let lambda = u.exp();

        let (log_prob, gradient) = compiled.compute(&[u]);

        // Manual gradient calculation
        // Prior: Gamma(2, 1) => log p = (2-1) * log(λ) - λ
        // Likelihood: N(4 | λ, √λ) => log p = -0.5 * (4-λ)²/λ - 0.5*log(λ) - constants
        // Jacobian: log|exp(u)| = u

        // d/du log_p = d/dλ log_p * dλ/du + d/du log_jacobian
        //            = d/dλ log_p * exp(u) + 1

        // d/dλ of prior = (2-1)/λ - 1 = 1/λ - 1
        let d_prior = 1.0 / lambda - 1.0;

        // d/dλ of likelihood (this is complex due to λ appearing in both mean and variance)
        // log p = -0.5 * (4-λ)²/λ - 0.5*log(λ) + const
        // d/dλ = -0.5 * [d/dλ((4-λ)²/λ)] - 0.5/λ
        //      = -0.5 * [-2(4-λ)/λ - (4-λ)²/λ²] - 0.5/λ
        //      = (4-λ)/λ + 0.5*(4-λ)²/λ² - 0.5/λ
        let diff = 4.0 - lambda;
        let d_likelihood = diff / lambda + 0.5 * diff * diff / (lambda * lambda) - 0.5 / lambda;

        // Total gradient with chain rule
        let expected_grad = (d_prior + d_likelihood).mul_add(lambda, 1.0); // +1 for Jacobian

        println!(
            "{:12.4} | {:8.4} | {:12.4} | {:12.4} | {:12.4}",
            u, lambda, log_prob, gradient[0], expected_grad
        );
    }

    println!("\nNote: At the mode, gradient should be close to 0");
    println!("For Gamma(2,1) prior with obs=4, posterior is Gamma(2+1, 1+1) = Gamma(3, 2)");
    println!("Mode of Gamma(α, β) = (α-1)/β = (3-1)/2 = 1.0");
    println!("So gradient should be ≈ 0 at u = ln(1) = 0");
}
