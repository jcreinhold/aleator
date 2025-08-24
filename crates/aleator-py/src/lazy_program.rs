//! Fixed lazy program execution for Python models with symbolic values.
//!
//! This module implements the Rust side of the lazy distribution approach,
//! allowing Python models with dependent parameters to be executed efficiently
//! with aleator's autodiff system.

#![allow(clippy::arithmetic_side_effects)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::values::TrackedValue;
use aleator_core::{ContextError, Program};
use fxhash::FxHashMap;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::execution_strategy::ExecutionStrategy;
use crate::transform_system::{DistributionType, TransformManager};

/// Specification for a value (constant, parameter, or operation).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ValueSpec {
    /// Constant value
    #[serde(rename = "constant")]
    Constant { value: f64 },

    /// Parameter reference
    #[serde(rename = "param")]
    Param { index: usize },

    /// Binary operation
    #[serde(rename = "op")]
    Op {
        op: String,
        left: Box<ValueSpec>,
        right: Box<ValueSpec>,
    },
}

impl ValueSpec {
    /// Resolve to concrete value given parameter values (execution mode).
    #[allow(dead_code)] // Used in non-autodiff mode
    pub fn resolve(&self, params: &FxHashMap<usize, f64>) -> Result<f64, String> {
        match self {
            Self::Constant { value } => Ok(*value),

            Self::Param { index } => params
                .get(index)
                .copied()
                .ok_or_else(|| format!("Missing parameter at index {index}")),

            Self::Op { op, left, right } => {
                let left_val = left.resolve(params)?;
                let right_val = right.resolve(params)?;

                match op.as_str() {
                    "add" => Ok(left_val + right_val),
                    "sub" => Ok(left_val - right_val),
                    "mul" => Ok(left_val * right_val),
                    "div" => {
                        if right_val.abs() < 1e-10 {
                            Err(format!("Division by near-zero value: {right_val}"))
                        } else {
                            Ok(left_val / right_val)
                        }
                    }
                    "pow" => Ok(left_val.powf(right_val)),
                    _ => Err(format!("Unknown operation: {op}")),
                }
            }
        }
    }

    /// Resolve to Value type given parameter Values.
    ///
    /// The new natural interface automatically handles recording vs execution mode
    /// via thread-local builder access, eliminating the need for explicit builder passing.
    pub fn resolve_as_value(&self, params: &FxHashMap<usize, TrackedValue>) -> Result<TrackedValue, String> {
        match self {
            Self::Constant { value } => Ok(TrackedValue::immediate(*value)),

            Self::Param { index } => params
                .get(index)
                .copied()
                .ok_or_else(|| format!("Missing parameter at index {index}")),

            Self::Op { op, left, right } => {
                // Natural interface: operations automatically use thread-local builder when available
                let left_val = left.resolve_as_value(params)?;
                let right_val = right.resolve_as_value(params)?;

                match op.as_str() {
                    "add" => Ok(left_val + right_val),
                    "sub" => Ok(left_val - right_val),
                    "mul" => Ok(left_val * right_val),
                    "div" => Ok(left_val / right_val),
                    "pow" => Ok(left_val.powf(right_val)),
                    _ => Err(format!("Unknown operation: {op}")),
                }
            }
        }
    }
}

/// Specification for a lazy distribution.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum DistSpec {
    Normal {
        mu: ValueSpec,
        sigma: ValueSpec,
    },
    Gamma {
        shape: ValueSpec,
        rate: ValueSpec,
    },
    Beta {
        alpha: ValueSpec,
        beta: ValueSpec,
    },
    Uniform {
        low: ValueSpec,
        high: ValueSpec,
    },
    Exponential {
        rate: ValueSpec,
    },
    Cauchy {
        location: ValueSpec,
        scale: ValueSpec,
    },
    HalfCauchy {
        scale: ValueSpec,
    },
    HalfNormal {
        sigma: ValueSpec,
    },
    StudentT {
        df: ValueSpec,
        loc: ValueSpec,
        scale: ValueSpec,
    },
    Bernoulli {
        p: ValueSpec,
    },
}

/// Operation in the lazy program.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Operation {
    /// Sample from a distribution
    Sample {
        name: String,
        distribution: DistSpec,
        param_idx: usize,
    },

    /// Observe data from a distribution
    Observe {
        name: String,
        distribution: DistSpec,
        value: f64,
    },
}

/// A lazy program that can be replayed with different parameters.
///
/// # Design Rationale
///
/// We store both raw operations and compiled strategy because:
/// - Operations are needed for serialization/introspection
/// - Compiled strategy provides optimal execution performance
/// - The memory overhead is acceptable given the performance gains
#[derive(Clone, Debug)]
pub struct LazyProgram {
    #[allow(dead_code)] // Used for serialization/debugging
    operations: Vec<Operation>,
    num_params: usize,
    /// Type-safe transform manager for parameters
    transform_manager: TransformManager,
    /// Pre-compiled execution strategy for performance
    execution_strategy: ExecutionStrategy,
}

impl LazyProgram {
    /// Create a new lazy program from operations.
    pub fn new(operations: Vec<Operation>, num_params: usize) -> Self {
        // Create transform manager with type-safe transforms
        let mut transform_manager = TransformManager::new(num_params);

        for op in &operations {
            if let Operation::Sample {
                distribution,
                param_idx,
                ..
            } = op
                && *param_idx < num_params
            {
                // Register the distribution type for this parameter
                let dist_type = match distribution {
                    DistSpec::Normal { .. } => DistributionType::Normal,
                    DistSpec::Beta { .. } => DistributionType::Beta,
                    DistSpec::Gamma { .. } => DistributionType::Gamma,
                    DistSpec::Uniform { .. } => DistributionType::Uniform,
                    DistSpec::Bernoulli { .. } => DistributionType::Bernoulli,
                    DistSpec::Exponential { .. } => DistributionType::Exponential,
                    DistSpec::Cauchy { .. } => DistributionType::Cauchy,
                    DistSpec::HalfCauchy { .. } => DistributionType::HalfCauchy,
                    DistSpec::HalfNormal { .. } => DistributionType::HalfNormal,
                    DistSpec::StudentT { .. } => DistributionType::StudentT,
                };
                transform_manager.register(*param_idx, dist_type);
            }
        }

        // Pre-compile execution strategy for optimal performance
        let execution_strategy = ExecutionStrategy::compile(&operations, transform_manager.clone(), num_params);

        Self {
            operations,
            num_params,
            transform_manager,
            execution_strategy,
        }
    }

    /// Get the number of parameters.
    pub fn num_params(&self) -> usize {
        self.num_params
    }

    /// Get transform types for parameters (for compatibility).
    pub fn param_transforms(&self) -> Vec<Option<String>> {
        (0..self.num_params)
            .map(|i| self.transform_manager.get_transform(i).map(|_| "Transform".to_string()))
            .collect()
    }
}

impl Program<GradientContext> for LazyProgram {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Use pre-compiled strategy for optimal performance
        // We chose to branch once at the top level rather than per-operation
        // because mode doesn't change during execution
        if ctx.is_recording() {
            self.execution_strategy.execute_recording(ctx)
        } else {
            self.execution_strategy.execute_evaluation(ctx)
        }
    }
}

/// Python wrapper for lazy program.
#[pyclass(name = "LazyProgram")]
pub struct PyLazyProgram {
    program: LazyProgram,
}

#[pymethods]
impl PyLazyProgram {
    /// Create a lazy program from JSON specification.
    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        // Parse the JSON
        let spec: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| PyValueError::new_err(format!("Invalid JSON: {e}")))?;

        // Extract operations and num_params
        let operations = spec
            .get("operations")
            .and_then(|v| v.as_array())
            .ok_or_else(|| PyValueError::new_err("Missing 'operations' field"))?;

        let num_params =
            spec.get("num_params")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| PyValueError::new_err("Missing or invalid 'num_params' field"))? as usize;

        // Parse operations
        let mut parsed_ops = Vec::new();
        for op_json in operations {
            let op: Operation = serde_json::from_value(op_json.clone())
                .map_err(|e| PyValueError::new_err(format!("Invalid operation: {e}")))?;
            parsed_ops.push(op);
        }

        Ok(Self {
            program: LazyProgram::new(parsed_ops, num_params),
        })
    }

    /// Get the number of parameters in the program.
    #[getter]
    fn num_params(&self) -> usize {
        self.program.num_params()
    }

    /// Get the parameter transforms for debugging.
    #[getter]
    fn param_transforms(&self) -> Vec<Option<String>> {
        self.program.param_transforms()
    }
}

impl PyLazyProgram {
    /// Get a clone of the internal program for use with autodiff.
    /// This is a Rust-only method, not exposed to Python.
    pub(crate) fn get_program(&self) -> LazyProgram {
        self.program.clone()
    }
}
