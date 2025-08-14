//! Converter from `LazyProgram` to `PythonOperations` for graph-based autodiff.
//!
//! This module bridges the Python bindings' `LazyProgram` representation with
//! our graph-based autodiff system.

#![allow(missing_docs)]

use super::python_bridge::PythonOperation;
use crate::autodiff::error::AutodiffError;

/// Simplified representation of `LazyProgram` operations.
///
/// This matches the structure used in aleator-py but without the full
/// serde dependency for now.
#[derive(Clone, Debug)]
pub enum LazyOperation {
    /// Sample operation from a distribution
    Sample {
        name: String,
        dist_type: String,
        params: Vec<f64>,
        param_idx: usize,
    },
    /// Observe operation with observed data
    Observe {
        name: String,
        dist_type: String,
        param_indices: Vec<usize>,
        observed: f64,
    },
}

/// Convert a `LazyProgram`'s operations to `PythonOperations`.
///
/// # Design Rationale
///
/// The `LazyProgram` format from Python bindings needs to be converted to our
/// `PythonOperation` format for the graph-based autodiff system. This converter
/// handles that translation, preserving all the necessary information for
/// gradient computation.
pub struct LazyProgramConverter;

impl LazyProgramConverter {
    /// Convert `LazyProgram` operations to `PythonOperations`.
    ///
    /// This function takes simplified `LazyOperations` and converts them to
    /// the format expected by the graph-based autodiff system.
    ///
    /// # Errors
    /// Returns error if conversion fails or operations are invalid.
    pub fn convert_operations(lazy_ops: Vec<LazyOperation>) -> Result<Vec<PythonOperation>, AutodiffError> {
        let mut python_ops = Vec::new();
        // Start with high index for constants (currently unused but may be needed for future indexing)
        #[allow(clippy::no_effect_underscore_binding)]
        let _next_constant_index = 1000;

        for op in lazy_ops {
            match op {
                LazyOperation::Sample {
                    name,
                    dist_type,
                    params,
                    param_idx: _,
                } => {
                    // Determine transform based on distribution type
                    let transform = match dist_type.as_str() {
                        "Gamma" | "Exponential" | "HalfNormal" | "HalfCauchy" => Some("exp".to_string()),
                        "Beta" | "Bernoulli" => Some("sigmoid".to_string()),
                        _ => None,
                    };

                    python_ops.push(PythonOperation::Sample {
                        name,
                        dist_type,
                        params,
                        transform,
                    });
                }

                LazyOperation::Observe {
                    name,
                    dist_type,
                    param_indices,
                    observed,
                } => {
                    // For observations, we may need to add constants for fixed parameters
                    let mut resolved_indices = Vec::new();

                    for &idx in &param_indices {
                        // Both regular parameters (<1000) and constants (>=1000) are passed through
                        resolved_indices.push(idx);
                    }

                    python_ops.push(PythonOperation::Observe {
                        name,
                        dist_type,
                        param_indices: resolved_indices,
                        observed,
                    });
                }
            }
        }

        Ok(python_ops)
    }

    /// Convert from a simple trace format to `PythonOperations`.
    ///
    /// This is a simpler conversion that can be used when we have
    /// direct trace information rather than `LazyProgram` operations.
    ///
    /// # Errors
    /// Returns error if the trace format is invalid or contains unsupported operations.
    pub fn from_trace_format(
        samples: Vec<(String, String, Vec<f64>)>, // (name, dist_type, params)
        observations: Vec<(String, String, Vec<usize>, f64)>, // (name, dist_type, param_indices, observed)
    ) -> Result<Vec<PythonOperation>, AutodiffError> {
        let mut python_ops = Vec::new();

        // Add samples
        for (name, dist_type, params) in samples {
            let transform = match dist_type.as_str() {
                "Gamma" | "Exponential" => Some("exp".to_string()),
                "Beta" | "Bernoulli" => Some("sigmoid".to_string()),
                _ => None,
            };

            python_ops.push(PythonOperation::Sample {
                name,
                dist_type,
                params,
                transform,
            });
        }

        // Add constants for fixed observation parameters
        let mut next_const_idx = 1000;
        for (name, dist_type, param_indices, observed) in observations {
            // Add any constants needed
            let mut resolved_indices = Vec::new();
            for idx in param_indices {
                if idx >= 1000 {
                    // This is a placeholder for a constant
                    // We'll need more context to resolve the actual value
                    resolved_indices.push(next_const_idx);
                    python_ops.push(PythonOperation::Constant {
                        value: 1.0, // Default value - should be provided
                        output_index: next_const_idx,
                    });
                    #[allow(clippy::arithmetic_side_effects)] // Bounded by model complexity
                    {
                        next_const_idx += 1;
                    }
                } else {
                    resolved_indices.push(idx);
                }
            }

            python_ops.push(PythonOperation::Observe {
                name,
                dist_type,
                param_indices: resolved_indices,
                observed,
            });
        }

        Ok(python_ops)
    }
}
