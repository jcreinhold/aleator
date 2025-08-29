//! Symbolic values for NUTS parameter dependencies.
//!
//! This module provides Python-accessible symbolic values that can
//! represent parameters and arithmetic operations during NUTS recording.

use super::super::algorithms::nuts::recording::SymbolicParameter;
use crate::internal::lazy_program::ValueSpec;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// Python symbolic value for NUTS parameters and expressions
#[pyclass(name = "SymbolicValue")]
#[derive(Clone)]
pub struct PySymbolicValue {
    inner: SymbolicValueType,
}

#[derive(Clone, Debug)]
enum SymbolicValueType {
    /// Reference to a model parameter
    Parameter { name: String, index: usize },

    /// Constant value
    Constant { value: f64 },

    /// Arithmetic operation
    Operation {
        op: String,
        left: Box<SymbolicValueType>,
        right: Box<SymbolicValueType>,
    },
}

impl PySymbolicValue {
    /// Create from symbolic parameter
    pub fn from_parameter(param: &SymbolicParameter) -> Self {
        Self {
            inner: SymbolicValueType::Parameter {
                name: param.name().to_string(),
                index: param.index(),
            },
        }
    }

    /// Create from constant value
    pub fn from_constant(value: f64) -> Self {
        Self {
            inner: SymbolicValueType::Constant { value },
        }
    }

    /// Convert to `ValueSpec` for `LazyProgram`
    pub fn to_value_spec(&self) -> ValueSpec {
        match &self.inner {
            SymbolicValueType::Parameter { index, .. } => ValueSpec::Param { index: *index },
            SymbolicValueType::Constant { value } => ValueSpec::Constant { value: *value },
            SymbolicValueType::Operation { op, left, right } => ValueSpec::Op {
                op: op.clone(),
                left: Box::new(Self::value_type_to_spec(left)),
                right: Box::new(Self::value_type_to_spec(right)),
            },
        }
    }

    fn value_type_to_spec(value_type: &SymbolicValueType) -> ValueSpec {
        match value_type {
            SymbolicValueType::Parameter { index, .. } => ValueSpec::Param { index: *index },
            SymbolicValueType::Constant { value } => ValueSpec::Constant { value: *value },
            SymbolicValueType::Operation { op, left, right } => ValueSpec::Op {
                op: op.clone(),
                left: Box::new(Self::value_type_to_spec(left)),
                right: Box::new(Self::value_type_to_spec(right)),
            },
        }
    }

    /// Extract symbolic value or constant from Python object
    fn extract_operand(obj: &Bound<'_, PyAny>) -> PyResult<SymbolicValueType> {
        // Try SymbolicValue first
        if let Ok(sym) = obj.extract::<Self>() {
            Ok(sym.inner)
        } else if let Ok(val) = obj.extract::<f64>() {
            Ok(SymbolicValueType::Constant { value: val })
        } else {
            Err(PyTypeError::new_err("Expected SymbolicValue or float"))
        }
    }
}

#[pymethods]
impl PySymbolicValue {
    /// Addition operation
    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let right = Self::extract_operand(other)?;
        Ok(Self {
            inner: SymbolicValueType::Operation {
                op: "add".to_string(),
                left: Box::new(self.inner.clone()),
                right: Box::new(right),
            },
        })
    }

    /// Subtraction operation
    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let right = Self::extract_operand(other)?;
        Ok(Self {
            inner: SymbolicValueType::Operation {
                op: "sub".to_string(),
                left: Box::new(self.inner.clone()),
                right: Box::new(right),
            },
        })
    }

    /// Multiplication operation
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let right = Self::extract_operand(other)?;
        Ok(Self {
            inner: SymbolicValueType::Operation {
                op: "mul".to_string(),
                left: Box::new(self.inner.clone()),
                right: Box::new(right),
            },
        })
    }

    /// Division operation
    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let right = Self::extract_operand(other)?;
        Ok(Self {
            inner: SymbolicValueType::Operation {
                op: "div".to_string(),
                left: Box::new(self.inner.clone()),
                right: Box::new(right),
            },
        })
    }

    /// Power operation
    fn __pow__(&self, other: &Bound<'_, PyAny>, _modulus: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let right = Self::extract_operand(other)?;
        Ok(Self {
            inner: SymbolicValueType::Operation {
                op: "pow".to_string(),
                left: Box::new(self.inner.clone()),
                right: Box::new(right),
            },
        })
    }

    /// String representation
    fn __repr__(&self) -> String {
        match &self.inner {
            SymbolicValueType::Parameter { name, index } => format!("Parameter({name}, idx={index})"),
            SymbolicValueType::Constant { value } => format!("Constant({value})"),
            SymbolicValueType::Operation { op, .. } => format!("Op({op}, ...)"),
        }
    }

    /// Get parameter name if this is a parameter
    #[getter]
    fn name(&self) -> Option<String> {
        match &self.inner {
            SymbolicValueType::Parameter { name, .. } => Some(name.clone()),
            _ => None,
        }
    }

    /// Get parameter index if this is a parameter
    #[getter]
    fn index(&self) -> Option<usize> {
        match &self.inner {
            SymbolicValueType::Parameter { index, .. } => Some(*index),
            _ => None,
        }
    }
}
