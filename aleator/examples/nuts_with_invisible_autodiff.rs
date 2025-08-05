//! Example demonstrating NUTS sampling with invisible autodiff.
//!
//! This example shows how to use the new invisible autodiff system
//! with NUTS for efficient gradient-based sampling.

#![allow(clippy::doc_markdown)]

use aleator::autodiff::invisible::GradientContext;
use aleator::autodiff::nuts_adapter::create_nuts_adapter;
use aleator_core::{Context, ContextError, Program, distributions::normal};

/// A simple Bayesian linear regression model.
///
/// Model:
/// - Prior: β ~ Normal(0, 1)
/// - Likelihood: y_i ~ Normal(β * x_i, σ)
#[derive(Clone)]
struct BayesianLinearRegression {
    x_data: Vec<f64>,
    y_data: Vec<f64>,
    sigma: f64,
}

impl Program<GradientContext> for BayesianLinearRegression {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Prior on slope parameter
        let beta = ctx.sample("beta", &normal(0.0, 1.0))?;

        // Likelihood for each data point
        for (i, (&x, &y)) in self.x_data.iter().zip(self.y_data.iter()).enumerate() {
            let mean = beta * x;
            ctx.observe(("y", i), &normal(mean, self.sigma), y)?;
        }

        Ok(beta)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🌰 NUTS with Invisible Autodiff Example");

    // Generate some synthetic data: y = 2x + noise
    let true_beta: f64 = 2.0;
    let x_data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y_data: Vec<f64> = x_data
        .iter()
        .map(|&x| true_beta.mul_add(x, fastrand::f64().mul_add(0.1, -0.05))) // Small noise
        .collect();

    println!("Generated data:");
    for (x, y) in x_data.iter().zip(y_data.iter()) {
        println!("  x = {x:.1}, y = {y:.3}");
    }
    println!("True beta = {true_beta:.1}");

    // Create model
    let model = BayesianLinearRegression {
        x_data,
        y_data,
        sigma: 0.1,
    };

    // Create NUTS adapter with invisible autodiff
    let adapter = create_nuts_adapter(model, 1); // 1 parameter (beta)

    println!("\n🎯 Testing gradient computation...");

    // Test gradient computation at a few points
    let test_points = vec![0.0, 1.0, 2.0, 3.0];

    for &beta in &test_points {
        match adapter.evaluate(&[beta]) {
            Ok((potential_energy, gradient)) => {
                println!(
                    "β = {:.1}: U = {:.6}, ∇U = [{:.6}]",
                    beta,
                    potential_energy,
                    gradient.first().copied().unwrap_or(f64::NAN)
                );
            }
            Err(e) => {
                eprintln!("Error at β = {beta:.1}: {e:?}");
            }
        }
    }

    // Show adapter metadata
    let metadata = adapter.metadata();
    println!("\n📊 Adapter Metadata:");
    println!("  Parameters: {}", metadata.num_params);
    println!("  Compiled: {}", metadata.is_compiled);
    println!("  Optimization level: {}", metadata.engine_config.optimization_level);
    println!("  SIMD enabled: {}", metadata.engine_config.enable_simd);

    // Demonstrate performance by running many evaluations
    println!("\n⚡ Performance test (1000 evaluations)...");
    let start = std::time::Instant::now();

    for i in 0..1000 {
        let beta = f64::from(i) * 0.01; // Values from 0 to 10
        let _result = adapter.evaluate(&[beta])?;
    }

    let elapsed = start.elapsed();
    println!(
        "  Time: {:.2?} ({:.1} μs/eval)",
        elapsed,
        elapsed.as_micros() as f64 / 1000.0
    );

    println!("\n✅ Example completed successfully!");
    println!("The NUTS adapter is ready for use with actual NUTS sampling.");

    Ok(())
}
