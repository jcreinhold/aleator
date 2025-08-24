//! Comprehensive diagnostic tests for NUTS autodiff system.
//!
//! These tests trace graph construction, verify gradient computation,
//! and help identify the root cause of NUTS failures with constrained distributions.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::float_cmp,
    clippy::panic
)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{beta, normal};
use aleator_autodiff::api::values::TrackedValue;
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::ParameterVector;
use aleator_nuts::LogProbabilityModel;
use aleator_nuts::NUTSAutodiffAdapter;
use aleator_nuts::dynamics::{SigmoidTransform, Transform, TransformRegistry, Unconstrained};
use approx::assert_relative_eq;
use std::collections::HashMap;
use std::sync::Arc;

/// Test framework for tracing autodiff operations.
#[derive(Debug)]
pub struct AutodiffTracer {
    /// Operations recorded during execution
    operations: Vec<String>,
    /// Parameter values at each step
    parameter_values: HashMap<String, f64>,
    /// Gradient values at each step
    gradient_values: HashMap<String, f64>,
}

impl Default for AutodiffTracer {
    fn default() -> Self {
        Self::new()
    }
}

impl AutodiffTracer {
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            parameter_values: HashMap::new(),
            gradient_values: HashMap::new(),
        }
    }

    pub fn record_operation(&mut self, op: String) {
        println!("TRACE: {op}");
        self.operations.push(op);
    }

    pub fn record_parameter(&mut self, name: String, value: f64) {
        println!("PARAM: {name} = {value}");
        self.parameter_values.insert(name, value);
    }

    pub fn record_gradient(&mut self, name: String, value: f64) {
        println!("GRAD: {name} = {value}");
        self.gradient_values.insert(name, value);
    }

    pub fn get_operations(&self) -> &[String] {
        &self.operations
    }

    pub fn get_parameter(&self, name: &str) -> Option<f64> {
        self.parameter_values.get(name).copied()
    }

    pub fn get_gradient(&self, name: &str) -> Option<f64> {
        self.gradient_values.get(name).copied()
    }
}

/// Simple Beta-Bernoulli model for testing constrained distributions.
#[derive(Clone)]
struct BetaBernoulliModel {
    pub observations: Vec<bool>,
    pub tracer: std::sync::Arc<std::sync::Mutex<AutodiffTracer>>,
}

impl BetaBernoulliModel {
    pub fn new(observations: Vec<bool>) -> Self {
        Self {
            observations,
            tracer: std::sync::Arc::new(std::sync::Mutex::new(AutodiffTracer::new())),
        }
    }

    pub fn with_tracer(observations: Vec<bool>, tracer: std::sync::Arc<std::sync::Mutex<AutodiffTracer>>) -> Self {
        Self { observations, tracer }
    }
}

impl Program<GradientContext> for BetaBernoulliModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Record the start of execution
        if let Ok(mut tracer) = self.tracer.lock() {
            tracer.record_operation("Starting Beta-Bernoulli model execution".to_string());
            tracer.record_operation(format!("Execution mode: {:?}", ctx.mode));
        }

        // Sample theta from Beta(2, 2) prior
        let theta = ctx.sample(auto(), &beta(2.0, 2.0))?;

        if let Ok(mut tracer) = self.tracer.lock() {
            tracer.record_operation("Sampled theta from Beta(2, 2)".to_string());
            if let TrackedValue::Immediate(val) = theta {
                tracer.record_parameter("theta".to_string(), val);
            } else {
                tracer.record_parameter("theta".to_string(), f64::NAN); // Placeholder for recording mode
            }
        }

        // Observe Bernoulli data
        for (i, &observation) in self.observations.iter().enumerate() {
            let obs_value = if observation { 1.0 } else { 0.0 };

            // Create Bernoulli distribution with parameter theta
            let bernoulli_dist = normal(theta, TrackedValue::from(0.1)); // Using normal as Bernoulli proxy
            ctx.observe(format!("obs_{i}"), &bernoulli_dist, obs_value)?;

            if let Ok(mut tracer) = self.tracer.lock() {
                tracer.record_operation(format!("Observed obs_{i} = {obs_value}"));
            }
        }

        Ok(theta)
    }
}

/// Simple Normal model for comparison (unconstrained).
#[derive(Clone)]
struct NormalModel {
    pub observation: f64,
    pub tracer: std::sync::Arc<std::sync::Mutex<AutodiffTracer>>,
}

impl NormalModel {
    pub fn new(observation: f64) -> Self {
        Self {
            observation,
            tracer: std::sync::Arc::new(std::sync::Mutex::new(AutodiffTracer::new())),
        }
    }
}

impl Program<GradientContext> for NormalModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        if let Ok(mut tracer) = self.tracer.lock() {
            tracer.record_operation("Starting Normal model execution".to_string());
        }

        // Sample mu from Normal(0, 1) prior - unconstrained
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        if let Ok(mut tracer) = self.tracer.lock() {
            if let TrackedValue::Immediate(val) = mu {
                tracer.record_parameter("mu".to_string(), val);
            } else {
                tracer.record_parameter("mu".to_string(), f64::NAN); // Placeholder for recording mode
            }
        }

        // Observe data from Normal(mu, 1)
        ctx.observe(auto(), &normal(mu, 1.0), self.observation)?;

        Ok(mu)
    }
}

#[test]
fn test_transform_registry_constraint_detection() {
    println!("\n=== Testing Transform Registry Constraint Detection ===");

    // Test that Beta distribution is correctly identified as needing unit interval constraint
    let beta_constraint = TransformRegistry::constraint_for_distribution("Beta");
    println!("Beta constraint: {beta_constraint:?}");
    assert!(matches!(
        beta_constraint,
        aleator_nuts::dynamics::Constraint::OpenUnitInterval
    ));

    // Test that Beta needs a transform
    assert!(TransformRegistry::needs_transform("Beta"));
    println!("Beta needs transform: true");

    // Test that Normal doesn't need a transform
    assert!(!TransformRegistry::needs_transform("Normal"));
    println!("Normal needs transform: false");

    // Test transform selection
    let transform = TransformRegistry::biject_to(beta_constraint);
    println!("Transform for Beta: {}", transform.name());
    assert_eq!(transform.name(), "sigmoid");
}

#[test]
fn test_sigmoid_transform_properties() {
    println!("\n=== Testing Sigmoid Transform Properties ===");

    let transform = SigmoidTransform;

    // Test forward transform at various points
    let test_points = [-10.0f64, -2.0, -1.0, 0.0, 1.0, 2.0, 10.0];

    for x in test_points {
        let unconstrained = Unconstrained::new(x);
        let constrained = transform.forward(unconstrained);
        let jacobian = transform.log_abs_det_jacobian(unconstrained);

        println!(
            "x={:6.2} → y={:8.6} (in [0,1]: {}), log|J|={:8.4}",
            x,
            constrained.value(),
            constrained.value() > 0.0 && constrained.value() < 1.0,
            jacobian
        );

        // Verify constraint satisfaction
        assert!(constrained.value() > 0.0 && constrained.value() < 1.0);

        // Test roundtrip
        let recovered = transform.inverse(constrained);
        assert_relative_eq!(x, recovered.value(), epsilon = 1e-10);
    }
}

#[test]
fn test_finite_difference_gradient_validation() {
    println!("\n=== Testing Finite Difference vs Analytical Gradients ===");

    let transform = SigmoidTransform;

    // Test gradient accuracy using finite differences
    for x in [-2.0f64, -0.5, 0.0, 0.5, 2.0] {
        let h = 1e-8f64;

        // Analytical gradient of sigmoid: y(1-y)
        let y = transform.forward(Unconstrained::new(x)).value();
        let analytical_grad = y * (1.0 - y);

        // Finite difference gradient
        let fd_grad = (transform.forward(Unconstrained::new(x + h)).value()
            - transform.forward(Unconstrained::new(x - h)).value())
            / (2.0 * h);

        println!(
            "x={:6.2}: analytical={:8.6}, finite_diff={:8.6}, error={:8.2e}",
            x,
            analytical_grad,
            fd_grad,
            (analytical_grad - fd_grad).abs()
        );

        assert_relative_eq!(analytical_grad, fd_grad, epsilon = 1e-6);
    }
}

#[test]
fn test_graph_construction_for_beta_model() {
    println!("\n=== Testing Graph Construction for Beta Model ===");

    let tracer = std::sync::Arc::new(std::sync::Mutex::new(AutodiffTracer::new()));
    let model = BetaBernoulliModel::with_tracer(
        vec![true, false, true],
        Arc::<std::sync::Mutex<AutodiffTracer>>::clone(&tracer),
    );

    // Test graph recording mode
    let mut ctx = GradientContext::new_recording();

    // Run the model to build the graph
    let result = model.run(&mut ctx);
    println!("Model execution result: {:?}", result.is_ok());

    if result.is_ok() {
        // Try to build the graph
        let graph_result = ctx.into_graph();
        match graph_result {
            Ok(graph) => {
                println!("Graph construction successful!");
                println!("Number of parameters: {}", graph.num_parameters);
                println!("Number of nodes: {}", graph.nodes.len());

                // Verify the graph has the expected structure
                assert_eq!(graph.num_parameters, 1); // Should have one parameter: theta
                assert!(graph.nodes.len() > 1); // Should have multiple nodes

                // Print graph pattern
                println!("Pattern: {:?}", graph.pattern);
            }
            Err(e) => {
                println!("Graph construction failed: {e:?}");
                panic!("Graph construction should succeed");
            }
        }
    } else {
        println!("Model execution failed: {:?}", result.err());
    }

    // Print tracer output
    if let Ok(tracer) = tracer.lock() {
        println!("Recorded operations:");
        for op in tracer.get_operations() {
            println!("  {op}");
        }
    }
}

#[test]
fn test_nuts_adapter_creation_and_gradient() {
    println!("\n=== Testing NUTS Adapter Creation and Gradient Computation ===");

    // Test with simple Normal model first (should work)
    let normal_model = NormalModel::new(2.0);

    let adapter = NUTSAutodiffAdapter::new(normal_model, 1);
    {
        println!("Normal model adapter created successfully");

        // Test gradient computation
        let test_params = ParameterVector::from_slice(&[0.5]);
        let result = adapter.log_prob_and_gradient(&test_params);

        match result {
            Ok((log_prob, gradient)) => {
                println!(
                    "Normal model - Log prob: {}, Gradient: {:?}",
                    log_prob,
                    gradient.as_slice()
                );
                assert!(log_prob.is_finite());
                assert!(gradient.as_slice().iter().all(|&g| g.is_finite()));
            }
            Err(e) => {
                println!("Normal model gradient computation failed: {e:?}");
                panic!("Normal model should work");
            }
        }
    }

    // Test with Beta model (may fail - this is what we're debugging)
    let beta_model = BetaBernoulliModel::new(vec![true, false, true]);

    println!("Attempting to create Beta model adapter...");
    // Note: This might panic due to the current issue, so we'll catch it
    let adapter_result = std::panic::catch_unwind(|| NUTSAutodiffAdapter::new(beta_model, 1));

    match adapter_result {
        Ok(adapter) => {
            println!("Beta model adapter created successfully");

            // Test gradient computation at various points
            let test_points = [
                vec![0.0],  // Center
                vec![-1.0], // Left
                vec![1.0],  // Right
                vec![-5.0], // Far left (should map to ~0 after sigmoid)
                vec![5.0],  // Far right (should map to ~1 after sigmoid)
            ];

            for params_vec in test_points {
                let test_params = ParameterVector::from_slice(&params_vec);
                let result = adapter.log_prob_and_gradient(&test_params);

                match result {
                    Ok((log_prob, gradient)) => {
                        // Apply sigmoid transform to see constrained value
                        let sigmoid = SigmoidTransform;
                        let constrained = sigmoid.forward(Unconstrained::new(params_vec[0]));

                        println!(
                            "Unconstrained: {:6.2} → Constrained: {:8.6} → Log prob: {:8.4}, Gradient: {:8.4}",
                            params_vec[0],
                            constrained.value(),
                            log_prob,
                            gradient.as_slice()[0]
                        );

                        if !log_prob.is_finite() || !gradient.as_slice()[0].is_finite() {
                            println!("WARNING: Non-finite values detected!");
                        }
                    }
                    Err(e) => {
                        println!("Gradient computation failed at {params_vec:?}: {e:?}");
                    }
                }
            }
        }
        Err(_) => {
            println!("Beta model adapter creation failed (panicked)");
            println!("This indicates a fundamental issue in the autodiff system for constrained distributions");
        }
    }
}

#[test]
fn test_transform_gradient_chain_rule() {
    println!("\n=== Testing Transform Gradient Chain Rule ===");

    let sigmoid = SigmoidTransform;

    // Test the chain rule for transforms:
    // If y = sigmoid(x) and we have f(y), then df/dx = (df/dy) * (dy/dx)
    // where dy/dx = y(1-y) for sigmoid

    for x in [-2.0f64, -0.5, 0.0, 0.5, 2.0] {
        let unconstrained = Unconstrained::new(x);
        let constrained = sigmoid.forward(unconstrained);
        let y = constrained.value();

        // Compute dy/dx analytically
        let dy_dx = y * (1.0 - y);

        // Compute Jacobian adjustment log|dy/dx|
        let log_jacobian = sigmoid.log_abs_det_jacobian(unconstrained);
        let jacobian_factor = log_jacobian.exp();

        println!("x={x:6.2} → y={y:8.6}, dy/dx={dy_dx:8.6}, |J|={jacobian_factor:8.6}, log|J|={log_jacobian:8.4}");

        // Verify that |J| = dy/dx
        assert_relative_eq!(jacobian_factor, dy_dx, epsilon = 1e-10);

        // Test boundary behavior
        if x < -5.0 {
            assert!(y < 0.01, "Far negative should map near 0");
            assert!(dy_dx < 0.01, "Gradient should be near 0 at boundaries");
        }
        if x > 5.0 {
            assert!(y > 0.99, "Far positive should map near 1");
            assert!(dy_dx < 0.01, "Gradient should be near 0 at boundaries");
        }
    }
}

#[test]
fn test_beta_log_probability_gradients() {
    println!("\n=== Testing Beta Distribution Log Probability Gradients ===");

    // Test the Beta log probability and its gradient analytically
    // Beta(x; α, β) ∝ x^(α-1) * (1-x)^(β-1)
    // log p(x) = (α-1)log(x) + (β-1)log(1-x) + const
    // d/dx log p(x) = (α-1)/x - (β-1)/(1-x)

    let alpha = 2.0f64;
    let beta_param = 2.0f64;

    let test_values = [0.1f64, 0.3, 0.5, 0.7, 0.9];

    for x in test_values {
        // Analytical gradient
        let analytical_grad = (alpha - 1.0) / x - (beta_param - 1.0) / (1.0 - x);

        // Numerical gradient using finite differences
        let h = 1e-8_f64;
        let log_p_plus = (alpha - 1.0).mul_add((x + h).ln(), (beta_param - 1.0) * (1.0 - x - h).ln());
        let log_p_minus = (alpha - 1.0).mul_add((x - h).ln(), (beta_param - 1.0) * (1.0 - x + h).ln());
        let numerical_grad = (log_p_plus - log_p_minus) / (2.0 * h);

        println!(
            "x={:4.1}: analytical_grad={:8.4}, numerical_grad={:8.4}, error={:8.2e}",
            x,
            analytical_grad,
            numerical_grad,
            (analytical_grad - numerical_grad).abs()
        );

        assert_relative_eq!(analytical_grad, numerical_grad, epsilon = 1e-6);
    }
}

#[test]
fn test_complete_transform_chain() {
    println!("\n=== Testing Complete Transform Chain: Unconstrained → Constrained → Log Prob ===");

    let sigmoid = SigmoidTransform;
    let alpha = 2.0f64;
    let beta_param = 2.0f64;

    // Test the complete chain: unconstrained x → constrained y → log p(y)
    for x in [-3.0f64, -1.0, 0.0, 1.0, 3.0] {
        // Step 1: Transform to constrained space
        let unconstrained = Unconstrained::new(x);
        let constrained = sigmoid.forward(unconstrained);
        let y: f64 = constrained.value();

        // Step 2: Compute log probability in constrained space
        let log_p = (alpha - 1.0f64).mul_add(y.ln(), (beta_param - 1.0f64) * (1.0 - y).ln());

        // Step 3: Compute gradient w.r.t. constrained parameter
        let grad_y = (alpha - 1.0f64) / y - (beta_param - 1.0) / (1.0 - y);

        // Step 4: Apply chain rule to get gradient w.r.t. unconstrained parameter
        let dy_dx = y * (1.0f64 - y); // Sigmoid derivative
        let grad_x = grad_y * dy_dx;

        // Step 5: Add Jacobian adjustment for probability density
        let log_jacobian = sigmoid.log_abs_det_jacobian(unconstrained);
        let adjusted_log_p = log_p + log_jacobian;

        // Compute derivative of log Jacobian correctly
        // log|J| = log(y) + log(1-y) where y = sigmoid(x)
        // d/dx[log|J|] = d/dx[log(y)] + d/dx[log(1-y)]
        //              = (1/y)(dy/dx) + (1/(1-y))(-dy/dx)
        //              = dy/dx * (1/y - 1/(1-y))
        //              = y(1-y) * (1/y - 1/(1-y))
        //              = (1-y) - y = 1 - 2y
        let jacobian_grad = 2.0f64.mul_add(-y, 1.0);
        let total_grad_x = grad_x + jacobian_grad;

        println!(
            "x={x:6.2} → y={y:6.4} → log_p={adjusted_log_p:8.4} → grad_y={grad_y:8.4} → grad_x={total_grad_x:8.4}"
        );

        // Verify numerical gradient
        let h = 1e-8f64;
        let y_plus = sigmoid.forward(Unconstrained::new(x + h)).value();
        let y_minus = sigmoid.forward(Unconstrained::new(x - h)).value();

        let log_p_plus = (alpha - 1.0).mul_add(y_plus.ln(), (beta_param - 1.0) * (1.0 - y_plus).ln())
            + sigmoid.log_abs_det_jacobian(Unconstrained::new(x + h));
        let log_p_minus = (alpha - 1.0).mul_add(y_minus.ln(), (beta_param - 1.0) * (1.0 - y_minus).ln())
            + sigmoid.log_abs_det_jacobian(Unconstrained::new(x - h));

        let numerical_grad = (log_p_plus - log_p_minus) / (2.0 * h);

        println!(
            "    Numerical check: grad_x={:8.4}, numerical={:8.4}, error={:8.2e}",
            total_grad_x,
            numerical_grad,
            (total_grad_x - numerical_grad).abs()
        );

        // The numerical and analytical gradients should match
        // Note: This might fail if there's a bug in the jacobian calculation
        if (total_grad_x - numerical_grad).abs() > 1e-5 {
            println!("WARNING: Large gradient error detected!");
        }
    }
}

#[test]
fn test_identify_gradient_issue_source() {
    println!("\n=== Identifying Gradient Issue Source ===");

    println!("This test systematically checks each component to isolate the bug:");

    // 1. Test pure sigmoid transform
    println!("\n1. Testing pure sigmoid transform:");
    let sigmoid = SigmoidTransform;
    for x in [-2.0f64, 0.0, 2.0] {
        let y = sigmoid.forward(Unconstrained::new(x)).value();
        let grad = y * (1.0f64 - y);
        println!("   sigmoid({x}) = {y}, gradient = {grad}");

        if grad < 1e-10 {
            println!("   WARNING: Vanishing gradient detected!");
        }
    }

    // 2. Test Beta log probability
    println!("\n2. Testing Beta log probability:");
    for y in [0.1_f64, 0.5, 0.9] {
        let log_p = (2.0f64 - 1.0).mul_add(y.ln(), (2.0f64 - 1.0) * (1.0f64 - y).ln());
        let grad = 1.0f64 / y - 1.0 / (1.0 - y);
        println!("   Beta log_p({y}) = {log_p}, gradient = {grad}");
    }

    // 3. Test chain rule application
    println!("\n3. Testing chain rule application:");
    for x in [-2.0f64, 0.0, 2.0] {
        let y = sigmoid.forward(Unconstrained::new(x)).value();
        let dy_dx = y * (1.0f64 - y);
        let dp_dy = 1.0f64 / y - 1.0 / (1.0f64 - y);
        let dp_dx = dp_dy * dy_dx;

        println!("   x={x}, y={y}, dy/dx={dy_dx}, dp/dy={dp_dy}, dp/dx={dp_dx}");

        if dp_dx.abs() < 1e-10 {
            println!("   WARNING: Total gradient vanishing!");
        }
    }

    // 4. Test Jacobian adjustment
    println!("\n4. Testing Jacobian adjustment:");
    for x in [-2.0f64, 0.0, 2.0] {
        let y = sigmoid.forward(Unconstrained::new(x)).value();
        let log_jacobian = sigmoid.log_abs_det_jacobian(Unconstrained::new(x));
        let expected_log_jacobian = y.ln() + (1.0f64 - y).ln();

        println!(
            "   x={}, log|J|={}, expected={}, error={}",
            x,
            log_jacobian,
            expected_log_jacobian,
            (log_jacobian - expected_log_jacobian).abs()
        );
    }

    println!("\nIf any warnings appear above, they indicate where the gradient issue originates.");
}
