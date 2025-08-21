#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};

// Test sqrt gradient computation
#[derive(Clone)]
struct SqrtTest;

impl Program<GradientContext> for SqrtTest {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample a parameter (will be positive due to exp transform)
        let x = ctx.sample("x", &normal(0.0, 1000.0))?; // Large variance = nearly flat prior

        // Use sqrt in the likelihood
        let sqrt_x = x.sqrt(None);

        // Observe with sqrt as standard deviation
        ctx.observe("obs", &normal(x, sqrt_x), 4.0)?;

        Ok(())
    }
}

fn main() {
    println!("=== Testing sqrt gradient ===\n");

    let model = SqrtTest;

    // Record model
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test gradient using finite differences
    println!("Finite difference verification:");
    println!(
        "{:^10} | {:^12} | {:^12} | {:^12} | {:^12}",
        "x", "f(x)", "autodiff", "finite_diff", "error"
    );
    println!("{}", "-".repeat(70));

    let epsilon = 1e-6;

    for i in 1..=10 {
        let x = f64::from(i) * 0.5;

        // Get autodiff gradient
        let (f_x, grad) = compiled.compute(&[x]);
        let autodiff_grad = grad[0];

        // Compute finite difference gradient
        let (f_plus, _) = compiled.compute(&[x + epsilon]);
        let (f_minus, _) = compiled.compute(&[x - epsilon]);
        let finite_diff_grad = (f_plus - f_minus) / (2.0 * epsilon);

        let error = (autodiff_grad - finite_diff_grad).abs();

        println!("{x:10.4} | {f_x:12.6} | {autodiff_grad:12.6} | {finite_diff_grad:12.6} | {error:12.2e}");
    }

    println!("\nManual gradient check at x=1.0:");
    let x = 1.0;
    let (_log_p, grad) = compiled.compute(&[x]);

    // For x=1 (no transform since we have large variance prior)
    // Prior: N(x | 0, 1000) ≈ constant (negligible contribution)
    // Likelihood: N(4 | x, √x) = N(4 | 1, 1)
    // log p = -0.5 * (4-1)² / 1 - 0.5 * log(1) + const
    //       = -0.5 * 9 - 0 + const = -4.5 + const

    // Gradient:
    // d/dx[-0.5*(4-x)²/x - 0.5*log(x)]
    // = (4-x)/x + 0.5*(4-x)²/x² - 0.5/x
    // At x=1: = 3/1 + 0.5*9/1 - 0.5/1 = 3 + 4.5 - 0.5 = 7.0

    println!("  Autodiff gradient: {:.4}", grad[0]);
    println!("  Expected (approx): 7.0");
}
