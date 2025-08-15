//! NUTS adapter for graph-based autodiff system.
//!
//! This module provides the integration between Python `LazyProgram` models
//! and the NUTS sampler through our graph-based autodiff system.

use crate::autodiff::infrastructure::errors::AutodiffError;
use crate::linalg::ParameterVector;
use crate::nuts::{LogProbabilityModel, NutsError, NutsResult};
use std::sync::Arc;

use super::super::python::bridge::{LazyProgramToGraph, PythonOperation};
use crate::autodiff::compiler::{CompiledGradient, Compiler};

/// NUTS adapter for graph-based models from Python.
///
/// # Design Rationale
///
/// This adapter bridges Python probabilistic models with NUTS sampling.
/// We compile the model once to machine code and then reuse that compiled
/// function for all gradient evaluations during sampling.
pub struct NUTSAdapter {
    /// The compiled gradient function
    compiled: Arc<CompiledGradient>,
    /// Number of parameters
    dimension: usize,
    /// Parameter transforms (for converting between constrained/unconstrained)
    transforms: Vec<Option<String>>,
}

impl NUTSAdapter {
    /// Create a new adapter from Python operations.
    ///
    /// # Design Rationale
    ///
    /// We compile the model graph once during initialization, then reuse
    /// the compiled function for efficient gradient computation during sampling.
    ///
    /// # Errors
    /// Returns error if the operations cannot be compiled or the graph is invalid.
    pub fn from_python_operations(operations: Vec<PythonOperation>) -> Result<Self, AutodiffError> {
        // Extract transform information from sample operations
        let mut transforms = Vec::new();
        for op in &operations {
            if let PythonOperation::Sample { transform, .. } = op {
                transforms.push(transform.clone());
            }
        }

        // Build the computation graph
        let graph = LazyProgramToGraph::from_python_operations(operations)?;
        let dimension = graph.num_parameters();

        // Compile to machine code
        let mut compiler = Compiler::new();
        let compiled = compiler.compile(&graph)?;

        Ok(Self {
            compiled: Arc::new(compiled),
            dimension,
            transforms,
        })
    }

    /// Get the parameter transforms.
    ///
    /// This is used by the Python bindings to convert between
    /// constrained and unconstrained parameter spaces.
    pub fn transforms(&self) -> &[Option<String>] {
        &self.transforms
    }
}

impl LogProbabilityModel for NUTSAdapter {
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, ParameterVector)> {
        // Convert ParameterVector to slice
        let params = position.as_slice();

        // Compute log probability and gradients
        let (log_prob, gradients) = self.compiled.compute(params);

        // Check for numerical issues
        if !log_prob.is_finite() {
            return Err(NutsError::NumericalInstability {
                message: format!("Non-finite log probability: {log_prob}"),
            });
        }

        if gradients.iter().any(|&g| !g.is_finite()) {
            return Err(NutsError::NumericalInstability {
                message: "Non-finite gradient detected".to_string(),
            });
        }

        // Convert gradient vector to ParameterVector
        let gradient = ParameterVector::from_slice(&gradients);

        Ok((log_prob, gradient))
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

/// Create a NUTS adapter from a `LazyProgram` specification.
///
/// This is the main entry point for Python integration.
///
/// # Errors
/// Returns error if the operations cannot be compiled or the graph is invalid.
pub fn create_nuts_adapter_from_lazy_program(operations: Vec<PythonOperation>) -> Result<NUTSAdapter, AutodiffError> {
    NUTSAdapter::from_python_operations(operations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::integration::PythonOperation;

    #[test]
    fn test_simple_model_adapter() {
        // Create a simple Normal model
        let operations = vec![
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

        let adapter = NUTSAdapter::from_python_operations(operations).expect("Should create adapter");

        assert_eq!(adapter.dimension(), 1);

        // Test gradient computation
        let position = ParameterVector::from_slice(&[1.0]);
        let (log_prob, gradient) = adapter
            .log_prob_and_gradient(&position)
            .expect("Should compute gradient");

        assert!(log_prob.is_finite());
        assert!(gradient.as_slice()[0].is_finite());
    }

    #[test]
    fn test_model_with_transforms() {
        // Create a model with transformed parameters
        let operations = vec![
            PythonOperation::Sample {
                name: "tau".to_string(),
                dist_type: "Gamma".to_string(),
                params: vec![2.0, 2.0],
                transform: Some("exp".to_string()),
            },
            PythonOperation::Sample {
                name: "p".to_string(),
                dist_type: "Beta".to_string(),
                params: vec![2.0, 5.0],
                transform: Some("sigmoid".to_string()),
            },
        ];

        let adapter = NUTSAdapter::from_python_operations(operations).expect("Should create adapter");

        assert_eq!(adapter.dimension(), 2);
        assert_eq!(adapter.transforms().len(), 2);
        assert_eq!(adapter.transforms()[0], Some("exp".to_string()));
        assert_eq!(adapter.transforms()[1], Some("sigmoid".to_string()));

        // Test gradient computation at origin (unconstrained space)
        let position = ParameterVector::from_slice(&[0.0, 0.0]);
        let (log_prob, gradient) = adapter
            .log_prob_and_gradient(&position)
            .expect("Should compute gradient");

        assert!(log_prob.is_finite());
        assert!(gradient.as_slice()[0].is_finite());
        assert!(gradient.as_slice()[1].is_finite());
    }

    #[test]
    fn test_numerical_stability_check() {
        // Create a model that might have numerical issues
        let operations = vec![PythonOperation::Sample {
            name: "x".to_string(),
            dist_type: "Normal".to_string(),
            params: vec![0.0, 1e-10], // Very small std
            transform: None,
        }];

        let adapter = NUTSAdapter::from_python_operations(operations).expect("Should create adapter");

        // Test at a point far from the mean (should still be stable)
        let position = ParameterVector::from_slice(&[1000.0]);
        let result = adapter.log_prob_and_gradient(&position);

        // The adapter should handle numerical issues gracefully
        match result {
            Ok((lp, grad)) => {
                // If successful, values should be finite
                assert!(lp.is_finite() || lp == f64::NEG_INFINITY);
                assert!(grad.as_slice()[0].is_finite());
            }
            Err(NutsError::NumericalInstability { .. }) => {
                // This is also acceptable - we caught the issue
            }
            Err(e) => panic!("Unexpected error: {e:?}"),
        }
    }
}
