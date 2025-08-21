#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{gamma, normal};
use aleator_autodiff::api::values::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_core::{ContextError, Program};
use aleator_linalg::ParameterVector;
use aleator_nuts::{LogProbabilityModel, integration::NUTSAutodiffAdapter};

#[derive(Clone)]
struct UnconstainedGaussian;

impl Program<GradientContext> for UnconstainedGaussian {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        ctx.sample("x", &normal(0.0, 1.0))?;
        Ok(())
    }
}

#[derive(Clone)]
struct ConstrainedGamma;

impl Program<GradientContext> for ConstrainedGamma {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        ctx.sample("lambda", &gamma(2.0, 1.0))?;
        Ok(())
    }
}

fn main() {
    println!("=== Debugging Constraint and Jacobian Handling ===\n");

    // Test 1: Unconstrained model (should have no jacobian)
    println!("1. Testing unconstrained model (N(0,1)):");

    let unconstrained_model = UnconstainedGaussian;
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            unconstrained_model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Check constraints
    println!(
        "  Parameter constraints: {:?}",
        graph.nodes.values().collect::<Vec<_>>()
    );

    // Test at x=0 (should be symmetric point)
    let (log_p, grad) = compiled.compute(&[0.0]);
    println!("  At x=0: log_p={:.6}, gradient={:.6}", log_p, grad[0]);

    // Test adapter wrapper
    let adapter = NUTSAutodiffAdapter::new(unconstrained_model, 1);
    let pos = ParameterVector::from_slice(&[0.0]);
    let (adapter_log_p, adapter_grad) = adapter.log_prob_and_gradient(&pos).unwrap();
    println!(
        "  Adapter at x=0: log_p={:.6}, gradient={:.6}",
        adapter_log_p, adapter_grad[0]
    );

    if (log_p - adapter_log_p).abs() > 1e-10 {
        println!("  ❌ MISMATCH: Direct and adapter log probabilities differ!");
    } else if (grad[0] - adapter_grad[0]).abs() > 1e-10 {
        println!("  ❌ MISMATCH: Direct and adapter gradients differ!");
    } else {
        println!("  ✅ Direct and adapter results match");
    }

    println!("\n2. Testing constrained model (Gamma(2,1)):");

    let constrained_model = ConstrainedGamma;
    let mut ctx2 = GradientContext::new_recording();
    let builder_ptr2 = ctx2.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr2, || {
            constrained_model.run(&mut ctx2).unwrap();
        });
    }

    let graph2 = ctx2.build_graph().unwrap();
    let mut compiler2 = JitCompiler::new();
    let compiled2 = compiler2.compile_graph(&graph2).unwrap();

    println!(
        "  Parameter constraints: {:?}",
        graph2.nodes.values().collect::<Vec<_>>()
    );

    // Test in unconstrained space
    let unconstrained = 0.0f64; // corresponds to lambda = exp(0) = 1
    let (log_p_unc, grad_unc) = compiled2.compute(&[unconstrained]);
    let constrained = compiled2.transform_to_constrained(&[unconstrained]);

    println!(
        "  Unconstrained x={:.3} -> Constrained lambda={:.3}",
        unconstrained, constrained[0]
    );
    println!("  Log prob={:.6}, gradient={:.6}", log_p_unc, grad_unc[0]);

    // Manual calculation for verification
    let lambda = constrained[0];
    let manual_log_prior = (2.0f64 - 1.0f64).mul_add(lambda.ln(), -lambda);
    let manual_jacobian = unconstrained; // log|d/dx exp(x)| = log(exp(x)) = x
    let expected_log_p = manual_log_prior + manual_jacobian;
    let expected_grad = ((2.0f64 - 1.0f64) / lambda - 1.0f64).mul_add(lambda, 1.0f64); // d/dx with chain rule

    println!("  Expected: log_p={expected_log_p:.6}, gradient={expected_grad:.6}");

    if (log_p_unc - expected_log_p).abs() > 1e-6 {
        println!("  ❌ MISMATCH: Log probability differs from expected!");
        println!("    Difference: {:.9}", log_p_unc - expected_log_p);
    } else if (grad_unc[0] - expected_grad).abs() > 1e-6 {
        println!("  ❌ MISMATCH: Gradient differs from expected!");
        println!("    Difference: {:.9}", grad_unc[0] - expected_grad);
    } else {
        println!("  ✅ Manual calculation matches");
    }

    // Test adapter wrapper
    let adapter2 = NUTSAutodiffAdapter::new(constrained_model, 1);
    let pos2 = ParameterVector::from_slice(&[unconstrained]);
    let (adapter_log_p2, adapter_grad2) = adapter2.log_prob_and_gradient(&pos2).unwrap();
    println!(
        "  Adapter: log_p={:.6}, gradient={:.6}",
        adapter_log_p2, adapter_grad2[0]
    );

    if (log_p_unc - adapter_log_p2).abs() > 1e-10 {
        println!("  ❌ MISMATCH: Direct and adapter log probabilities differ!");
    } else if (grad_unc[0] - adapter_grad2[0]).abs() > 1e-10 {
        println!("  ❌ MISMATCH: Direct and adapter gradients differ!");
    } else {
        println!("  ✅ Direct and adapter results match");
    }

    println!("\n3. Testing constraint transforms:");

    // Test transform correctness
    let unconstrained_vals = vec![-2.0, -1.0, 0.0, 1.0, 2.0];

    println!("  Unconstrained -> Constrained (exp):");
    for &u in &unconstrained_vals {
        let c = compiled2.transform_to_constrained(&[u]);
        let expected = u.exp();
        println!("    {:.3} -> {:.6} (expected: {:.6})", u, c[0], expected);

        if (c[0] - expected).abs() > 1e-10 {
            println!("      ❌ Transform error!");
        }
    }

    println!("  Constrained -> Unconstrained (log):");
    let constrained_vals = vec![0.1, 0.5, 1.0, 2.0, 5.0];
    for &c in &constrained_vals {
        let u = compiled2.transform_to_unconstrained(&[c]);
        let expected = c.ln();
        println!("    {:.3} -> {:.6} (expected: {:.6})", c, u[0], expected);

        if (u[0] - expected).abs() > 1e-10 {
            println!("      ❌ Inverse transform error!");
        }
    }
}
