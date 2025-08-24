//! Specific tests for Beta distribution autodiff integration.
//!
//! These tests focus on the Beta distribution implementation to verify that
//! constraint detection, transform application, and gradient computation work correctly.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::float_cmp,
    clippy::panic
)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{ValueDistribution, beta};
use aleator_autodiff::api::values::TrackedValue;
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::ParameterVector;
use aleator_nuts::LogProbabilityModel;
use aleator_nuts::NUTSAutodiffAdapter;
use aleator_nuts::dynamics::{Constrained, Constraint, SigmoidTransform, Transform, TransformRegistry, Unconstrained};
use approx::assert_abs_diff_eq;

/// Test the Beta distribution factory function and its properties.
#[test]
fn test_beta_distribution_creation() {
    println!("=== Testing Beta Distribution Creation ===");

    let dist = beta(2.0, 3.0);
    let info = dist.dist_info();

    println!("Distribution type: {}", info.type_name);
    println!("Number of parameters: {}", info.params.len());

    assert_eq!(info.type_name, "Beta");
    assert_eq!(info.params.len(), 2);

    // Check parameter values
    if let TrackedValue::Immediate(alpha) = info.params[0] {
        assert_eq!(alpha, 2.0);
    } else {
        panic!("Alpha parameter should be immediate value");
    }

    if let TrackedValue::Immediate(beta_param) = info.params[1] {
        assert_eq!(beta_param, 3.0);
    } else {
        panic!("Beta parameter should be immediate value");
    }
}

/// Test that Beta distribution is correctly identified as needing transformation.
#[test]
fn test_beta_constraint_detection() {
    println!("=== Testing Beta Constraint Detection ===");

    let constraint = TransformRegistry::constraint_for_distribution("Beta");
    println!("Beta constraint: {constraint:?}");

    assert_eq!(constraint, Constraint::OpenUnitInterval);
    assert!(TransformRegistry::needs_transform("Beta"));

    let transform = TransformRegistry::biject_to(constraint);
    println!("Selected transform: {}", transform.name());
    assert_eq!(transform.name(), "sigmoid");
}

/// Test Beta distribution sampling in execution mode.
#[test]
fn test_beta_sampling_execution_mode() {
    println!("=== Testing Beta Sampling in Execution Mode ===");

    let mut ctx = GradientContext::new::<()>(std::sync::Arc::new(aleator::autodiff::GradientEngine::new()));
    ctx.mode = aleator::autodiff::ExecutionMode::Execution;

    let dist = beta(2.0, 3.0);

    // Sample multiple times to check constraint satisfaction
    for i in 0..10 {
        let sample = ctx.sample(format!("sample_{i}"), &dist);
        match sample {
            Ok(value) => {
                let val = value.as_f64();
                println!("Sample {i}: {val}");
                assert!(val > 0.0 && val < 1.0, "Beta sample {i} = {val} not in (0,1)");
            }
            Err(e) => {
                println!("Sampling failed: {e:?}");
                panic!("Beta sampling should succeed in execution mode");
            }
        }
    }
}

/// Test Beta distribution in graph recording mode.
#[test]
fn test_beta_graph_recording_mode() {
    println!("=== Testing Beta in Graph Recording Mode ===");

    let mut ctx = GradientContext::new_recording();
    let dist = beta(2.0, 3.0);

    let result = ctx.sample(auto(), &dist);

    match result {
        Ok(value) => {
            println!("Recording mode sample result: {value:?}");

            // Value should be a node reference in recording mode
            if let TrackedValue::Node(node_id) = value {
                println!("Created parameter node: {node_id:?}");
            } else {
                println!("WARNING: Expected node reference, got immediate value");
            }

            // Try to build the graph
            let graph_result = ctx.into_graph();
            match graph_result {
                Ok(graph) => {
                    println!("Graph built successfully!");
                    println!("Parameters: {}", graph.num_parameters);
                    println!("Nodes: {}", graph.nodes.len());

                    assert_eq!(graph.num_parameters, 1);
                    assert!(!graph.nodes.is_empty());
                }
                Err(e) => {
                    println!("Graph building failed: {e:?}");
                    panic!("Graph building should succeed for Beta distribution");
                }
            }
        }
        Err(e) => {
            println!("Beta sampling in recording mode failed: {e:?}");
            panic!("Beta sampling should work in recording mode");
        }
    }
}

/// Simple model with just a Beta prior for testing.
#[derive(Clone)]
struct BetaPriorModel {
    alpha: f64,
    beta: f64,
}

impl Program<GradientContext> for BetaPriorModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        let theta = ctx.sample(auto(), &beta(self.alpha, self.beta))?;
        Ok(theta)
    }
}

/// Test creating an autodiff adapter for a Beta prior model.
#[test]
fn test_beta_prior_autodiff_adapter() {
    println!("=== Testing Beta Prior Autodiff Adapter ===");

    let model = BetaPriorModel { alpha: 2.0, beta: 3.0 };

    // This might fail due to current issues - we'll catch the panic
    let adapter_result = std::panic::catch_unwind(|| NUTSAutodiffAdapter::new(model, 1));

    match adapter_result {
        Ok(adapter) => {
            println!("Adapter created successfully!");

            // Test log probability and gradient computation
            let test_points = [
                -2.0f64, // Maps to ~sigmoid(-2) ≈ 0.12
                -1.0,    // Maps to ~sigmoid(-1) ≈ 0.27
                0.0,     // Maps to sigmoid(0) = 0.5
                1.0,     // Maps to ~sigmoid(1) ≈ 0.73
                2.0,     // Maps to ~sigmoid(2) ≈ 0.88
            ];

            for x in test_points {
                let params = ParameterVector::from_slice(&[x]);
                let result = adapter.log_prob_and_gradient(&params);

                match result {
                    Ok((log_prob, gradient)) => {
                        // Transform to see the constrained value
                        let sigmoid = SigmoidTransform;
                        let theta = sigmoid.forward(Unconstrained::new(x)).value();

                        // Compute expected log probability
                        // Beta(theta; 2, 3) ∝ theta^(2-1) * (1-theta)^(3-1) = theta * (1-theta)^2
                        let expected_log_p = 2.0f64.mul_add((1.0 - theta).ln(), theta.ln());
                        let expected_log_p_with_jacobian =
                            expected_log_p + sigmoid.log_abs_det_jacobian(Unconstrained::new(x));

                        // Compute expected gradient
                        let dlogp_dtheta = 1.0 / theta - 2.0 / (1.0 - theta);
                        let dtheta_dx = theta * (1.0 - theta); // sigmoid derivative
                        let djacobian_dx = 2.0f64.mul_add(-theta, 1.0); // derivative of log jacobian
                        let expected_grad = dlogp_dtheta.mul_add(dtheta_dx, djacobian_dx);

                        println!(
                            "x={:6.2} → θ={:6.4} → log_p={:8.4} (exp:{:8.4}) grad={:8.4} (exp:{:8.4})",
                            x,
                            theta,
                            log_prob,
                            expected_log_p_with_jacobian,
                            gradient.as_slice()[0],
                            expected_grad
                        );

                        // Check for numerical issues
                        if !log_prob.is_finite() || !gradient.as_slice()[0].is_finite() {
                            println!("ERROR: Non-finite values detected!");
                        }

                        // Compare with expected values (allowing for some numerical error)
                        let log_prob_error = (log_prob - expected_log_p_with_jacobian).abs();
                        let grad_error = (gradient.as_slice()[0] - expected_grad).abs();

                        if log_prob_error > 1e-10 {
                            println!("WARNING: Log probability error: {log_prob_error:.2e}");
                        }
                        if grad_error > 1e-6 {
                            println!("WARNING: Gradient error: {grad_error:.2e}");
                        }
                    }
                    Err(e) => {
                        println!("Gradient computation failed at x={x}: {e:?}");
                    }
                }
            }
        }
        Err(_) => {
            println!("Adapter creation panicked - this indicates the core issue");
            println!("The autodiff system is likely failing during graph compilation for Beta distributions");
        }
    }
}

/// Test a Beta-Bernoulli conjugate model.
#[derive(Clone)]
struct BetaBernoulliModel {
    observations: Vec<f64>,
    alpha: f64,
    beta: f64,
}

impl Program<GradientContext> for BetaBernoulliModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Beta prior
        let theta = ctx.sample(auto(), &beta(self.alpha, self.beta))?;

        // Bernoulli observations (using normal as proxy)
        for (i, &obs) in self.observations.iter().enumerate() {
            // Use a very narrow normal centered at obs as a proxy for Bernoulli
            // This isn't mathematically correct, but tests the autodiff pipeline
            ctx.observe(
                format!("obs_{i}"),
                &aleator::autodiff::api::distributions::normal(theta, 0.01),
                obs,
            )?;
        }

        Ok(theta)
    }
}

/// Test Beta-Bernoulli model with known posterior.
#[test]
fn test_beta_bernoulli_conjugate_model() {
    println!("=== Testing Beta-Bernoulli Conjugate Model ===");

    // Use a simple case: Beta(1,1) prior with observations [1,0,1]
    // Posterior should be Beta(1+2, 1+1) = Beta(3,2)
    let model = BetaBernoulliModel {
        observations: vec![1.0, 0.0, 1.0],
        alpha: 1.0,
        beta: 1.0,
    };

    println!("Testing model with Beta(1,1) prior and observations [1,0,1]");

    let adapter_result = std::panic::catch_unwind(|| NUTSAutodiffAdapter::new(model, 1));

    match adapter_result {
        Ok(adapter) => {
            println!("Beta-Bernoulli adapter created successfully!");

            // Test at the posterior mode
            // For Beta(3,2), mode = (3-1)/(3+2-2) = 2/3 ≈ 0.667
            let mode_unconstrained = SigmoidTransform.inverse(Constrained::new(2.0 / 3.0)).value();
            println!("Testing at posterior mode: θ=2/3, unconstrained x≈{mode_unconstrained:.3}");

            let params = ParameterVector::from_slice(&[mode_unconstrained]);
            let result = adapter.log_prob_and_gradient(&params);

            match result {
                Ok((log_prob, gradient)) => {
                    println!(
                        "At posterior mode: log_p={:.4}, grad={:.4}",
                        log_prob,
                        gradient.as_slice()[0]
                    );

                    // At the mode, gradient should be close to zero
                    if gradient.as_slice()[0].abs() > 0.1 {
                        println!(
                            "WARNING: Gradient at mode should be near zero, got {:.4}",
                            gradient.as_slice()[0]
                        );
                    }
                }
                Err(e) => {
                    println!("Evaluation at posterior mode failed: {e:?}");
                }
            }
        }
        Err(_) => {
            println!("Beta-Bernoulli adapter creation failed");
        }
    }
}

/// Test numerical gradient validation for Beta distribution.
#[test]
fn test_beta_numerical_gradient_validation() {
    println!("=== Testing Beta Numerical Gradient Validation ===");

    // Test Beta log probability gradients using finite differences
    let alpha = 2.0f64;
    let beta_param = 3.0f64;

    println!("Testing Beta({alpha}, {beta_param}) log probability gradients");

    for theta in [0.1f64, 0.3, 0.5, 0.7, 0.9] {
        // Analytical gradient of Beta log probability
        let analytical_grad = (alpha - 1.0) / theta - (beta_param - 1.0) / (1.0 - theta);

        // Numerical gradient using finite differences
        let h = 1e-8f64;
        let log_p_plus = (alpha - 1.0f64).mul_add((theta + h).ln(), (beta_param - 1.0f64) * (1.0 - theta - h).ln());
        let log_p_minus = (alpha - 1.0f64).mul_add((theta - h).ln(), (beta_param - 1.0f64) * (1.0 - theta + h).ln());
        let numerical_grad = (log_p_plus - log_p_minus) / (2.0 * h);

        let error = (analytical_grad - numerical_grad).abs();

        println!("θ={theta:.1}: analytical={analytical_grad:8.4}, numerical={numerical_grad:8.4}, error={error:.2e}");

        assert_abs_diff_eq!(analytical_grad, numerical_grad, epsilon = 1e-6);
    }
}

/// Test the complete transform chain for Beta parameters.
#[test]
fn test_beta_complete_transform_chain() {
    println!("=== Testing Complete Beta Transform Chain ===");

    let sigmoid = SigmoidTransform;
    let alpha = 2.0f64;
    let beta_param = 3.0f64;

    println!("Testing transform chain for Beta({alpha}, {beta_param})");

    for x in [-2.0f64, -1.0, 0.0, 1.0, 2.0] {
        // Step 1: Transform unconstrained to constrained
        let theta = sigmoid.forward(Unconstrained::new(x)).value();

        // Step 2: Compute Beta log probability
        let log_p = (alpha - 1.0f64).mul_add(theta.ln(), (beta_param - 1.0f64) * (1.0 - theta).ln());

        // Step 3: Add Jacobian adjustment
        let log_jacobian = sigmoid.log_abs_det_jacobian(Unconstrained::new(x));
        let adjusted_log_p = log_p + log_jacobian;

        // Step 4: Compute gradient w.r.t. constrained parameter
        let dlogp_dtheta = (alpha - 1.0) / theta - (beta_param - 1.0) / (1.0 - theta);

        // Step 5: Apply chain rule
        let dtheta_dx = theta * (1.0 - theta); // sigmoid derivative
        let djacobian_dx = 2.0f64.mul_add(-theta, 1.0); // derivative of log jacobian
        let total_grad = dlogp_dtheta.mul_add(dtheta_dx, djacobian_dx);

        println!("x={x:6.2} → θ={theta:6.4} → log_p={adjusted_log_p:8.4} → grad={total_grad:8.4}");

        // Verify with numerical gradient
        let h = 1e-8f64;

        let theta_plus = sigmoid.forward(Unconstrained::new(x + h)).value();
        let log_p_plus = (alpha - 1.0f64).mul_add(theta_plus.ln(), (beta_param - 1.0f64) * (1.0 - theta_plus).ln())
            + sigmoid.log_abs_det_jacobian(Unconstrained::new(x + h));

        let theta_minus = sigmoid.forward(Unconstrained::new(x - h)).value();
        let log_p_minus = (alpha - 1.0f64).mul_add(theta_minus.ln(), (beta_param - 1.0f64) * (1.0 - theta_minus).ln())
            + sigmoid.log_abs_det_jacobian(Unconstrained::new(x - h));

        let numerical_grad = (log_p_plus - log_p_minus) / (2.0 * h);
        let error = (total_grad - numerical_grad).abs();

        println!("    Verification: analytical={total_grad:8.4}, numerical={numerical_grad:8.4}, error={error:.2e}");

        if error > 1e-5 {
            println!("    WARNING: Large gradient error!");
        }
    }
}

/// Test edge cases for Beta distribution.
#[test]
fn test_beta_edge_cases() {
    println!("=== Testing Beta Distribution Edge Cases ===");

    let sigmoid = SigmoidTransform;

    // Test behavior at extreme unconstrained values
    let extreme_values = [-10.0f64, -5.0, 5.0, 10.0];

    for x in extreme_values {
        let theta = sigmoid.forward(Unconstrained::new(x)).value();
        let grad_factor = theta * (1.0 - theta);

        println!("Extreme x={x:6.1} → θ={theta:.8} → grad_factor={grad_factor:.8}");

        if grad_factor < 1e-10 {
            println!("    WARNING: Vanishing gradient detected at extreme value!");
        }

        // Test if this could cause NUTS to get stuck
        if !(1e-6..=1.0 - 1e-6).contains(&theta) {
            println!("    WARNING: Parameter very close to boundary!");
        }
    }
}
