#![allow(clippy::unwrap_used)] // Example/debug code

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::gamma;
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct SimpleGammaWithObservation {
    alpha: f64,
    beta: f64,
    observation: f64,
}

impl Program<GradientContext> for SimpleGammaWithObservation {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        use aleator_autodiff::api::distributions::normal;

        // Sample lambda ~ Gamma(alpha, beta)
        let lambda = ctx.sample("lambda", &gamma(self.alpha, self.beta))?;

        // Observe with a normal likelihood
        let std = lambda.sqrt(None);
        ctx.observe("obs", &normal(lambda, std), self.observation)?;

        Ok(())
    }
}

fn main() {
    // Test with simple gamma
    let model = SimpleGammaWithObservation {
        alpha: 2.0,
        beta: 1.0,
        observation: 3.0,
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

    // Test at unconstrained value log(4) ≈ 1.386 (posterior mean)
    let x = 1.386f64;
    let params = vec![x];
    let (log_prob, gradients) = compiled.compute(&params);

    let lambda = x.exp();
    println!("\nAt unconstrained x={x} (constrained lambda={lambda}):");
    println!("  Log prob: {log_prob}");
    println!("  Gradient: {gradients:?}");

    // Compute expected log probability
    // log p(x, obs) = log p(lambda) + log p(obs|lambda) + log|Jacobian|
    // where lambda = exp(x)

    // Gamma log PDF: (alpha-1)*log(lambda) - beta*lambda + const
    let log_gamma_const = 2.0f64 * 1.0_f64.ln(); // alpha * log(beta) - log_gamma(alpha) where log_gamma(2) = 0
    let log_p_lambda = lambda.ln() - lambda + log_gamma_const;

    // Normal log PDF: -0.5 * ((obs - mean)/std)^2 - 0.5*log(2*pi) - log(std)
    let std = lambda.sqrt();
    let log_p_obs = (-0.5f64).mul_add(
        ((3.0f64 - lambda) / std).powi(2),
        -(0.5f64 * (2.0f64 * std::f64::consts::PI).ln()),
    ) - std.ln();

    // Log Jacobian for exp transform
    let log_jacobian = x;

    let expected_log_prob = log_p_lambda + log_p_obs + log_jacobian;

    println!("\n  Expected components:");
    println!("    log p(lambda): {log_p_lambda}");
    println!("    log p(obs|lambda): {log_p_obs}");
    println!("    log Jacobian: {log_jacobian}");
    println!("    Total expected: {expected_log_prob}");

    println!("\n  Difference: {}", (log_prob - expected_log_prob).abs());
}
