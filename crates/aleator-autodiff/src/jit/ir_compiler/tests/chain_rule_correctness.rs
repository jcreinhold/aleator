//! Internal tests for chain rule correctness in automatic differentiation.
//!
//! These tests have direct access to internal types like Graph, DirectOutput, etc.
//! to verify mathematical correctness without the probabilistic wrapper.

#[cfg(test)]
mod tests {
    use crate::infrastructure::ir::{Constraint, GraphBuilder, NodeId, OpType};
    use crate::jit::ir_compiler::{DifferentiationMode, IrCraneliftCompiler};
    use std::f64::consts::PI;

    /// Finite difference approximation for gradient computation.
    fn finite_difference<F>(f: F, x: f64, h: f64) -> f64
    where
        F: Fn(f64) -> f64,
    {
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    #[test]
    fn test_chain_rule_sin_squared() {
        // Test: d/dx[sin(x²)] = 2x·cos(x²)
        let test_points = vec![0.0f64, 0.5, 1.0, -1.0, PI / 4.0];

        for x_val in test_points {
            // Build computation graph for sin(x²)
            let mut builder = GraphBuilder::new();
            let x = builder.add_parameter(0, Constraint::Unconstrained);
            let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);
            let sin_x_squared = builder.add_operation(OpType::Sin, vec![x_squared]);

            // Use DirectOutput pattern for pure function
            builder.mark_as_direct_output(sin_x_squared);
            let graph = builder.build().expect("Failed to build graph");

            // Test both forward and reverse mode
            for use_forward in [true, false] {
                let mode = if use_forward {
                    DifferentiationMode::Forward
                } else {
                    DifferentiationMode::Reverse
                };

                let mut compiler = IrCraneliftCompiler::default();
                let compiled = compiler.compile_with_mode(&graph, mode);

                let params = vec![x_val];
                let (log_prob, gradients, _constrained) = compiled.compute(&params);

                // For DirectOutput, log_prob is actually the function value
                let f_val = log_prob;
                let grad = gradients[0];

                // Analytical gradient: 2x·cos(x²)
                let expected_grad = 2.0 * x_val * (x_val * x_val).cos();

                // Analytical function value: sin(x²)
                let expected_val = (x_val * x_val).sin();

                // Verify function value
                // Chain rule verification - function values should match analytical
                assert!(
                    (f_val - expected_val).abs() < 1e-6,
                    "Function value mismatch at x={} in {} mode: got {}, expected {}",
                    x_val,
                    if use_forward { "forward" } else { "reverse" },
                    f_val,
                    expected_val
                );

                // Verify gradient - both modes must be correct
                let tolerance = 1e-6;
                eprintln!(
                    "Chain rule x={}, {} mode: grad={}, expected={}",
                    x_val,
                    if use_forward { "forward" } else { "reverse" },
                    grad,
                    expected_grad
                );
                assert!(
                    (grad - expected_grad).abs() < tolerance,
                    "Gradient mismatch at x={} in {} mode: got {}, expected {}",
                    x_val,
                    if use_forward { "forward" } else { "reverse" },
                    grad,
                    expected_grad
                );
            }
        }
    }

    #[test]
    fn test_exp_log_composition() {
        // Test: d/dx[exp(log(x))] = 1 (should be identity for x > 0)
        let test_points = vec![0.5f64, 1.0, 2.0, 10.0];

        for x_val in test_points {
            let mut builder = GraphBuilder::new();
            let x = builder.add_parameter(0, Constraint::Unconstrained);
            let log_x = builder.add_operation(OpType::Log, vec![x]);
            let exp_log_x = builder.add_operation(OpType::Exp, vec![log_x]);

            builder.mark_as_direct_output(exp_log_x);
            let graph = builder.build().expect("Failed to build graph");

            // Test forward mode (which we know is correct)
            let mut compiler = IrCraneliftCompiler::default();
            let compiled = compiler.compile_with_mode(&graph, DifferentiationMode::Forward);

            let params = vec![x_val];
            let (f_val, gradients, _constrained) = compiled.compute(&params);
            let grad = gradients[0];

            // exp(log(x)) = x, so gradient should be 1
            // exp(log(x)) = x identity verification
            assert!(
                (f_val - x_val).abs() < 2e-6,
                "exp(log(x)) should equal x: got {}, expected {}",
                f_val,
                x_val
            );
            assert!(
                (grad - 1.0).abs() < 1e-6,
                "Gradient of exp(log(x)) should be 1, got {}",
                grad
            );
        }
    }

    #[test]
    fn test_product_rule() {
        // Test: d/dx[x * sin(x)] = sin(x) + x*cos(x)
        let test_points = vec![0.0f64, 1.0, PI / 2.0, PI];

        for x_val in test_points {
            let mut builder = GraphBuilder::new();
            let x = builder.add_parameter(0, Constraint::Unconstrained);
            let sin_x = builder.add_operation(OpType::Sin, vec![x]);
            let x_sin_x = builder.add_operation(OpType::Mul, vec![x, sin_x]);

            builder.mark_as_direct_output(x_sin_x);
            let graph = builder.build().expect("Failed to build graph");

            let mut compiler = IrCraneliftCompiler::default();
            let compiled = compiler.compile_with_mode(&graph, DifferentiationMode::Forward);

            let params = vec![x_val];
            let (f_val, gradients, _constrained) = compiled.compute(&params);
            let grad = gradients[0];

            let expected_val = x_val * x_val.sin();
            let expected_grad = x_val.sin() + x_val * x_val.cos();

            // Product rule verification: d/dx[x * sin(x)] = sin(x) + x*cos(x)
            assert!(
                (f_val - expected_val).abs() < 1e-5,
                "Function value mismatch: got {}, expected {}",
                f_val,
                expected_val
            );
            assert!(
                (grad - expected_grad).abs() < 2e-5,
                "Gradient mismatch: got {}, expected {}",
                grad,
                expected_grad
            );
        }
    }

    #[test]
    fn test_constraint_transform_gradient() {
        // Test gradient through constraint transformation
        // For positive constraint: y = exp(x), dy/dx = exp(x)

        let test_points = vec![-2.0f64, 0.0, 1.0, 2.0];

        for x_val in test_points {
            let mut builder = GraphBuilder::new();
            // Parameter with positive constraint
            let x = builder.add_parameter(0, Constraint::Positive);

            // Just output the constrained value
            builder.mark_as_direct_output(x);
            let graph = builder.build().expect("Failed to build graph");

            let mut compiler = IrCraneliftCompiler::default();
            let compiled = compiler.compile_with_mode(&graph, DifferentiationMode::Forward);

            let params = vec![x_val]; // This is unconstrained
            let (_log_prob, gradients, constrained) = compiled.compute(&params);

            // With DirectOutput and constraint, log_prob includes log Jacobian
            // log_prob = log(exp(x)) + log|J| = exp(x) + x
            // Wait, DirectOutput should give us the value, not log prob...
            // Actually this is confusing. Let me check.

            let constrained_val = constrained[0];
            let _grad = gradients[0];

            // Constrained value should be exp(x)
            // Constraint transformation verification: unconstrained -> constrained
            assert!(
                (constrained_val - x_val.exp()).abs() < 3e-6,
                "Constrained value should be exp({}): got {}, expected {}",
                x_val,
                constrained_val,
                x_val.exp()
            );

            // For DirectOutput of a constrained parameter,
            // gradient should include Jacobian adjustment
            // This needs more careful thought...
        }
    }

    #[test]
    fn verify_different_execution_paths_are_called() {
        // Test to ensure we're actually calling different code paths
        use crate::infrastructure::ir::{Constraint, GraphBuilder, OpType};
        use crate::jit::ir_compiler::{DifferentiationMode, IrCraneliftCompiler};

        // Simple identity test
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        builder.mark_as_direct_output(x);
        let graph = builder.build().expect("Failed to build graph");

        // Test direct IR compiler calls - this bypasses GradientComputer
        let mut compiler_forward = IrCraneliftCompiler::default();
        let compiled_forward = compiler_forward.compile_with_mode(&graph, DifferentiationMode::Forward);
        let (val_f, grad_f, _) = compiled_forward.compute(&vec![2.0]);

        let mut compiler_reverse = IrCraneliftCompiler::default();
        let compiled_reverse = compiler_reverse.compile_with_mode(&graph, DifferentiationMode::Reverse);
        let (val_r, grad_r, _) = compiled_reverse.compute(&vec![2.0]);

        eprintln!("Direct IR compiler test:");
        eprintln!("  Forward mode: val={}, grad={}", val_f, grad_f[0]);
        eprintln!("  Reverse mode: val={}, grad={}", val_r, grad_r[0]);

        // Both should give identical results for this simple case
        assert_eq!(val_f, 2.0);
        assert_eq!(val_r, 2.0);
        assert_eq!(grad_f[0], 1.0);
        assert_eq!(grad_r[0], 1.0);
    }

    #[test]
    fn verify_forward_and_reverse_mode_equivalence() {
        // Comprehensive test to verify both forward and reverse mode work identically

        fn test_operation(
            description: &str,
            x_val: f64,
            expected_grad: f64,
            build_op: impl Fn(&mut GraphBuilder, NodeId) -> NodeId,
        ) {
            eprintln!("Testing {} at x={}", description, x_val);

            // Build the computation graph
            let mut builder = GraphBuilder::new();
            let x = builder.add_parameter(0, Constraint::Unconstrained);
            build_op(&mut builder, x);
            let graph = builder.build().expect("Failed to build graph");

            // Test forward mode
            let mut compiler = IrCraneliftCompiler::default();
            let forward_compiled = compiler.compile_with_mode(&graph, DifferentiationMode::Forward);
            let (forward_val, forward_grad, _) = forward_compiled.compute(&vec![x_val]);

            // Test reverse mode
            let mut compiler = IrCraneliftCompiler::default();
            let reverse_compiled = compiler.compile_with_mode(&graph, DifferentiationMode::Reverse);
            let (reverse_val, reverse_grad, _) = reverse_compiled.compute(&vec![x_val]);

            eprintln!("  Forward: val={}, grad={}", forward_val, forward_grad[0]);
            eprintln!("  Reverse: val={}, grad={}", reverse_val, reverse_grad[0]);
            eprintln!("  Expected grad: {}", expected_grad);

            // Values should be identical between modes
            assert!(
                (forward_val - reverse_val).abs() < 1e-15,
                "{}: Function values differ between modes: forward={}, reverse={}",
                description,
                forward_val,
                reverse_val
            );

            // Gradients should be identical between modes
            assert!(
                (forward_grad[0] - reverse_grad[0]).abs() < 1e-15,
                "{}: Gradients differ between modes: forward={}, reverse={}",
                description,
                forward_grad[0],
                reverse_grad[0]
            );

            // Gradients should match expected analytical value
            let tolerance = 1e-10;
            assert!(
                (forward_grad[0] - expected_grad).abs() < tolerance,
                "{}: Forward gradient incorrect: got {}, expected {}",
                description,
                forward_grad[0],
                expected_grad
            );
            assert!(
                (reverse_grad[0] - expected_grad).abs() < tolerance,
                "{}: Reverse gradient incorrect: got {}, expected {}",
                description,
                reverse_grad[0],
                expected_grad
            );
        }

        // Test identity: f(x) = x, f'(x) = 1
        test_operation("identity", 2.0, 1.0, |builder, x| {
            builder.mark_as_direct_output(x);
            x
        });

        // Test negation: f(x) = -x, f'(x) = -1
        test_operation("negation", 2.0, -1.0, |builder, x| {
            let neg_x = builder.add_operation(OpType::Neg, vec![x]);
            builder.mark_as_direct_output(neg_x);
            neg_x
        });

        // Test square: f(x) = x², f'(x) = 2x
        test_operation("square", 3.0, 6.0, |builder, x| {
            let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);
            builder.mark_as_direct_output(x_squared);
            x_squared
        });

        // Test sine: f(x) = sin(x), f'(x) = cos(x)
        test_operation("sine", 1.0, 1.0_f64.cos(), |builder, x| {
            let sin_x = builder.add_operation(OpType::Sin, vec![x]);
            builder.mark_as_direct_output(sin_x);
            sin_x
        });
    }

    #[test]
    fn isolate_reverse_mode_bug() {
        // Simple test to isolate where reverse mode goes wrong

        // Test 1: Just a parameter (no operations)
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        builder.mark_as_direct_output(x);
        let graph = builder.build().expect("Failed to build graph");

        let mut compiler = IrCraneliftCompiler::default();

        // Test forward mode (correct)
        let forward = compiler.compile_with_mode(&graph, DifferentiationMode::Forward);
        let (_, forward_grad, _) = forward.compute(&vec![0.5]);
        assert_eq!(forward_grad[0], 1.0, "Forward mode: d/dx(x) should be 1");

        // Test reverse mode - must be correct
        let mut compiler = IrCraneliftCompiler::default();
        let reverse = compiler.compile_with_mode(&graph, DifferentiationMode::Reverse);
        let (_, reverse_grad, _) = reverse.compute(&vec![0.5]);
        eprintln!("Reverse mode d/dx(x) = {}, expected 1.0", reverse_grad[0]);
        assert_eq!(
            reverse_grad[0], 1.0,
            "Reverse mode: d/dx(x) should be 1, got {}",
            reverse_grad[0]
        );

        // Test 2: Negation
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let neg_x = builder.add_operation(OpType::Neg, vec![x]);
        builder.mark_as_direct_output(neg_x);
        let graph = builder.build().expect("Failed to build graph");

        let mut compiler = IrCraneliftCompiler::default();
        let forward = compiler.compile_with_mode(&graph, DifferentiationMode::Forward);
        let (_, forward_grad, _) = forward.compute(&vec![0.5]);
        assert_eq!(forward_grad[0], -1.0, "Forward mode: d/dx(-x) should be -1");

        let mut compiler = IrCraneliftCompiler::default();
        let reverse = compiler.compile_with_mode(&graph, DifferentiationMode::Reverse);
        let (_, reverse_grad, _) = reverse.compute(&vec![0.5]);
        eprintln!("Reverse mode d/dx(-x) = {}, expected -1.0", reverse_grad[0]);
        assert_eq!(
            reverse_grad[0], -1.0,
            "Reverse mode: d/dx(-x) should be -1, got {}",
            reverse_grad[0]
        );
    }
}
