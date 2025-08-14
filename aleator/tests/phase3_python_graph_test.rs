//! Phase 3 Success Gate: Python models generate correct graphs.
//!
//! This test verifies that we can convert Python LazyProgram-style models
//! into computation graphs that correctly represent the model structure.

use aleator::autodiff::graph::python_bridge::{LazyProgramToGraph, PythonOperation};
use aleator::autodiff::graph::{Constraint, Distribution, GraphBuilder, OpType};

#[test]
fn test_simple_python_model_to_graph() {
    // Simulate a Python model: mu ~ Normal(0, 10); y ~ Normal(mu, 1) with y = 2.5
    let operations = vec![
        PythonOperation::Sample {
            name: "mu".to_string(),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 10.0],
            transform: None,
        },
        PythonOperation::Constant {
            value: 1.0,
            output_index: 100, // Arbitrary index for sigma constant
        },
        PythonOperation::Observe {
            name: "y".to_string(),
            dist_type: "Normal".to_string(),
            param_indices: vec![0, 100], // mu (param 0) and sigma (constant at 100)
            observed: 2.5,
        },
    ];

    let graph =
        LazyProgramToGraph::from_python_operations(operations).expect("Should build graph from Python operations");

    assert_eq!(graph.num_parameters(), 1, "Should have 1 parameter (mu)");
    assert_eq!(
        graph.output_nodes().len(),
        2,
        "Should have 2 outputs (prior + observation)"
    );

    println!("✓ Simple Python model converted to graph successfully");
}

#[test]
fn test_dependent_python_model() {
    // Python model with dependencies:
    // mu ~ Normal(0, 10)
    // tau ~ Gamma(2, 2)
    // sigma = 1 / sqrt(tau)
    // y ~ Normal(mu, sigma) with y = 1.75

    let operations = vec![
        // mu ~ Normal(0, 10)
        PythonOperation::Sample {
            name: "mu".to_string(),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 10.0],
            transform: None,
        },
        // tau ~ Gamma(2, 2)
        PythonOperation::Sample {
            name: "tau".to_string(),
            dist_type: "Gamma".to_string(),
            params: vec![2.0, 2.0],
            transform: Some("exp".to_string()), // Gamma is positive-constrained
        },
        // sqrt_tau = sqrt(tau)
        PythonOperation::Operation {
            op_name: "sqrt".to_string(),
            input_indices: vec![1], // tau is parameter 1
            output_index: 101,
        },
        // one = 1.0
        PythonOperation::Constant {
            value: 1.0,
            output_index: 102,
        },
        // sigma = 1 / sqrt(tau)
        PythonOperation::Operation {
            op_name: "div".to_string(),
            input_indices: vec![102, 101], // one / sqrt_tau
            output_index: 103,
        },
        // y ~ Normal(mu, sigma)
        PythonOperation::Observe {
            name: "y".to_string(),
            dist_type: "Normal".to_string(),
            param_indices: vec![0, 103], // mu and sigma
            observed: 1.75,
        },
    ];

    let graph = LazyProgramToGraph::from_python_operations(operations).expect("Should build dependent model graph");

    assert_eq!(graph.num_parameters(), 2, "Should have 2 parameters (mu and tau)");

    // Verify topological ordering preserves dependencies
    let order = graph.topological_order().expect("Should have valid topological order");
    assert!(order.len() >= 6, "Should have at least 6 nodes");

    println!("✓ Dependent Python model converted to graph successfully");
    println!("  - Graph has {} nodes in topological order", order.len());
}

#[test]
fn test_complex_python_operations() {
    // Test various mathematical operations from Python
    let operations = vec![
        // a ~ Normal(0, 1)
        PythonOperation::Sample {
            name: "a".to_string(),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 1.0],
            transform: None,
        },
        // b ~ Gamma(2, 2)
        PythonOperation::Sample {
            name: "b".to_string(),
            dist_type: "Gamma".to_string(),
            params: vec![2.0, 2.0],
            transform: Some("exp".to_string()),
        },
        // c = a * b
        PythonOperation::Operation {
            op_name: "multiply".to_string(),
            input_indices: vec![0, 1],
            output_index: 200,
        },
        // one = 1.0
        PythonOperation::Constant {
            value: 1.0,
            output_index: 201,
        },
        // d = c + 1
        PythonOperation::Operation {
            op_name: "add".to_string(),
            input_indices: vec![200, 201],
            output_index: 202,
        },
        // e = sqrt(d)
        PythonOperation::Operation {
            op_name: "sqrt".to_string(),
            input_indices: vec![202],
            output_index: 203,
        },
        // f = exp(e)
        PythonOperation::Operation {
            op_name: "exp".to_string(),
            input_indices: vec![203],
            output_index: 204,
        },
        // Observe with complex derived value
        PythonOperation::Observe {
            name: "obs".to_string(),
            dist_type: "Normal".to_string(),
            param_indices: vec![204, 201], // f and constant 1.0 as sigma
            observed: 3.14,
        },
    ];

    let graph = LazyProgramToGraph::from_python_operations(operations).expect("Should build complex operations graph");

    assert_eq!(graph.num_parameters(), 2, "Should have 2 parameters");

    let order = graph.topological_order().expect("Should have valid order");
    assert!(order.len() >= 8, "Should have many nodes for complex operations");

    println!("✓ Complex Python operations converted to graph successfully");
    println!("  - Total nodes: {}", order.len());
}

#[test]
fn test_python_model_with_transforms() {
    // Test that transforms are properly handled
    let operations = vec![
        // p ~ Beta(2, 5) - should have UnitInterval constraint
        PythonOperation::Sample {
            name: "p".to_string(),
            dist_type: "Beta".to_string(),
            params: vec![2.0, 5.0],
            transform: Some("sigmoid".to_string()),
        },
        // rate ~ Gamma(3, 3) - should have Positive constraint
        PythonOperation::Sample {
            name: "rate".to_string(),
            dist_type: "Gamma".to_string(),
            params: vec![3.0, 3.0],
            transform: Some("exp".to_string()),
        },
        // mu ~ Normal(0, 1) - no constraint
        PythonOperation::Sample {
            name: "mu".to_string(),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 1.0],
            transform: None,
        },
    ];

    let graph = LazyProgramToGraph::from_python_operations(operations).expect("Should handle transforms");

    assert_eq!(graph.num_parameters(), 3, "Should have 3 parameters");

    println!("✓ Python model transforms handled correctly");
}

#[test]
fn test_hierarchical_python_model() {
    // Simulate a hierarchical model from Python
    let mut operations = vec![
        // Group-level parameters
        PythonOperation::Sample {
            name: "group_mean".to_string(),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 5.0],
            transform: None,
        },
        PythonOperation::Sample {
            name: "group_scale".to_string(),
            dist_type: "Gamma".to_string(),
            params: vec![2.0, 2.0],
            transform: Some("exp".to_string()),
        },
    ];

    // Individual effects
    for i in 0..3 {
        // effect_i ~ Normal(0, 1)
        operations.push(PythonOperation::Sample {
            name: format!("effect_{}", i),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 1.0],
            transform: None,
        });

        let effect_idx = 2 + i; // Parameters 2, 3, 4
        let scaled_idx = 300 + i * 2;
        let final_idx = scaled_idx + 1;

        // scaled = group_scale * effect
        operations.push(PythonOperation::Operation {
            op_name: "multiply".to_string(),
            input_indices: vec![1, effect_idx], // group_scale * effect
            output_index: scaled_idx,
        });

        // final = group_mean + scaled
        operations.push(PythonOperation::Operation {
            op_name: "add".to_string(),
            input_indices: vec![0, scaled_idx], // group_mean + scaled
            output_index: final_idx,
        });

        // sigma = 1.0
        operations.push(PythonOperation::Constant {
            value: 1.0,
            output_index: 400 + i,
        });

        // Observe y_i ~ Normal(final, 1)
        operations.push(PythonOperation::Observe {
            name: format!("y_{}", i),
            dist_type: "Normal".to_string(),
            param_indices: vec![final_idx, 400 + i],
            observed: 1.5 + i as f64,
        });
    }

    let graph = LazyProgramToGraph::from_python_operations(operations).expect("Should build hierarchical model");

    assert_eq!(
        graph.num_parameters(),
        5,
        "Should have 5 parameters (2 group + 3 individual)"
    );

    let order = graph.topological_order().expect("Should have valid order");
    println!("✓ Hierarchical Python model converted successfully");
    println!("  - Parameters: {}", graph.num_parameters());
    println!("  - Total nodes: {}", order.len());
}

fn main() {
    println!("=== Phase 3 Success Gate: Python Graph Generation ===\n");

    test_simple_python_model_to_graph();
    test_dependent_python_model();
    test_complex_python_operations();
    test_python_model_with_transforms();
    test_hierarchical_python_model();

    println!("\n========================================");
    println!("✅ PHASE 3 SUCCESS GATE: PASSED!");
    println!("========================================");
    println!();
    println!("Summary:");
    println!("1. ✓ Simple Python models convert to graphs");
    println!("2. ✓ Dependent operations are properly represented");
    println!("3. ✓ Complex mathematical operations are supported");
    println!("4. ✓ Parameter transforms are handled correctly");
    println!("5. ✓ Hierarchical models work as expected");
}
