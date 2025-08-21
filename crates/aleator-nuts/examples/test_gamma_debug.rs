#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::gamma;
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct SimpleGamma {
    alpha: f64,
    beta: f64,
}

impl Program<GradientContext> for SimpleGamma {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let _lambda = ctx.sample("lambda", &gamma(self.alpha, self.beta))?;
        // Just sample, no observations
        Ok(())
    }
}

fn main() {
    // Test with simple gamma
    let model = SimpleGamma {
        alpha: 2.0f64,
        beta: 1.0f64,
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

    // Test at unconstrained value 0 -> constrained value exp(0) = 1
    let params = vec![0.0f64];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("At unconstrained x=0 (constrained lambda=exp(0)=1):");
    println!("  Log prob: {log_prob}");
    println!("  Gradient: {gradients:?}");

    // For Gamma(2, 1), at lambda=1:
    // log p(lambda) = (alpha-1)*log(lambda) - beta*lambda + const
    //               = (2-1)*log(1) - 1*1 + const
    //               = 0 - 1 + const
    // Plus log Jacobian from exp transform = x = 0
    // So total log prob = -1 + const (where const = alpha*log(beta) - log_gamma(alpha))

    // log_gamma(2) = log(1!) = log(1) = 0
    let const_term = 2.0f64.mul_add(1.0_f64.ln(), -0.0);
    let expected_log_prob = -1.0 + const_term + 0.0; // Last 0.0 is log Jacobian

    println!("  Expected log prob: {expected_log_prob}");

    // Gradient should include both the prior gradient and Jacobian gradient
    // d/dx log p(exp(x)) = d/d(lambda) log p(lambda) * exp(x) + 1
    // At lambda=1: d/d(lambda) log p(lambda) = (alpha-1)/lambda - beta = 1/1 - 1 = 0
    // So gradient = 0 * 1 + 1 = 1

    println!("  Expected gradient: 1.0");

    // Test at unconstrained value 1 -> constrained value exp(1) ≈ 2.718
    let params = vec![1.0f64];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("\nAt unconstrained x=1 (constrained lambda=exp(1)≈2.718):");
    println!("  Log prob: {log_prob}");
    println!("  Gradient: {gradients:?}");

    let lambda = 1.0_f64.exp();
    let expected_log_prob = (2.0f64 - 1.0f64).mul_add(lambda.ln(), -(1.0f64 * lambda)) + const_term + 1.0f64; // Last 1.0 is log Jacobian
    let prior_grad = (2.0 - 1.0) / lambda - 1.0;
    let expected_grad = prior_grad.mul_add(lambda, 1.0); // Chain rule + Jacobian

    println!("  Expected log prob: {expected_log_prob}");
    println!("  Expected gradient: {expected_grad}");
}
