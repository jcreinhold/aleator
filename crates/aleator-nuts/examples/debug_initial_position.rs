#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{beta, gamma};
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct TestGamma;

impl Program<GradientContext> for TestGamma {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let _lambda = ctx.sample("lambda", &gamma(2.0, 1.0))?;
        Ok(())
    }
}

#[derive(Clone)]
struct TestBeta;

impl Program<GradientContext> for TestBeta {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let _p = ctx.sample("p", &beta(2.0, 2.0))?;
        Ok(())
    }
}

fn test_model<P: Program<GradientContext> + Clone>(model: &P, name: &str, initial_unconstrained: f64) {
    println!("\n=== Testing {name} ===");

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

    // Test at initial position
    let params = vec![initial_unconstrained];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("  Initial unconstrained: {initial_unconstrained}");
    println!(
        "  Transformed to constrained: {:?}",
        compiled.transform_to_constrained(&params)
    );
    println!("  Log prob: {log_prob}");
    println!("  Gradient: {gradients:?}");

    // Check if log prob is reasonable (not -inf or nan)
    if !log_prob.is_finite() || log_prob < -1000.0 {
        println!("  WARNING: Log prob is unreasonable!");
    }
}

fn main() {
    // Test gamma with initial = 1.0 (as used in test)
    // In unconstrained space, this transforms to exp(1.0) ≈ 2.718
    test_model(&TestGamma, "Gamma", 1.0);

    // Test beta with initial = 0.5 (as used in test)
    // In unconstrained space, this transforms to sigmoid(0.5) ≈ 0.622
    test_model(&TestBeta, "Beta", 0.5);

    // What if the tests actually meant constrained space?
    // For gamma, if we want lambda=1.0, we need unconstrained = log(1) = 0
    test_model(&TestGamma, "Gamma (corrected)", 0.0);

    // For beta, if we want p=0.5, we need unconstrained = logit(0.5) = 0
    test_model(&TestBeta, "Beta (corrected)", 0.0);
}
