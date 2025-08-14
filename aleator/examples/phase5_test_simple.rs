//! Simple test for Phase 5 integration
//!
//! Minimal test to debug the numerical stability issue.

use aleator::autodiff::graph::{GraphNUTSAdapter, PythonOperation};
use aleator::linalg::ParameterVector;
use aleator::nuts::LogProbabilityModel;
use tracing_subscriber;

fn main() {
    // Set up tracing
    tracing_subscriber::fmt().with_env_filter("aleator=debug").init();

    println!("Testing simple Normal model...\n");

    // Create the simplest possible model: just a prior
    let operations = vec![PythonOperation::Sample {
        name: "mu".to_string(),
        dist_type: "Normal".to_string(),
        params: vec![0.0, 10.0],
        transform: None,
    }];

    println!("Creating adapter with operations: {:#?}", operations);

    let adapter = GraphNUTSAdapter::from_python_operations(operations).expect("Should create adapter");

    println!("Adapter created successfully");
    println!("  Dimension: {}", adapter.dimension());

    // Test gradient computation at different points
    for &mu_val in &[0.0, 1.0, -1.0, 5.0] {
        println!("\nTesting at mu = {}", mu_val);
        let position = ParameterVector::from_slice(&[mu_val]);

        match adapter.log_prob_and_gradient(&position) {
            Ok((log_prob, gradient)) => {
                println!("  Log prob: {:.6}", log_prob);
                println!("  Gradient: {:.6}", gradient.as_slice()[0]);
            }
            Err(e) => {
                println!("  ERROR: {:?}", e);
            }
        }
    }

    println!("\n---\n");

    // Now test with an observation
    let operations_with_obs = vec![
        PythonOperation::Sample {
            name: "mu".to_string(),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 10.0],
            transform: None,
        },
        PythonOperation::Constant {
            value: 1.0,
            output_index: 100,
        },
        PythonOperation::Observe {
            name: "y".to_string(),
            dist_type: "Normal".to_string(),
            param_indices: vec![0, 100],
            observed: 2.5,
        },
    ];

    println!("Creating adapter with observation...");

    let adapter2 = GraphNUTSAdapter::from_python_operations(operations_with_obs).expect("Should create adapter");

    println!("Testing with observation at mu = 0.0");
    let position = ParameterVector::from_slice(&[0.0]);

    match adapter2.log_prob_and_gradient(&position) {
        Ok((log_prob, gradient)) => {
            println!("  Log prob: {:.6}", log_prob);
            println!("  Gradient: {:.6}", gradient.as_slice()[0]);
        }
        Err(e) => {
            println!("  ERROR: {:?}", e);

            // Let's also try different values
            println!("\nTrying mu = 2.5 (closer to observation)");
            let position2 = ParameterVector::from_slice(&[2.5]);
            match adapter2.log_prob_and_gradient(&position2) {
                Ok((log_prob, gradient)) => {
                    println!("  Log prob: {:.6}", log_prob);
                    println!("  Gradient: {:.6}", gradient.as_slice()[0]);
                }
                Err(e) => {
                    println!("  ERROR again: {:?}", e);
                }
            }
        }
    }
}
