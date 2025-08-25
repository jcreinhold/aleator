//! JIT compilation validation using `OpType` methods.
//!
//! This module provides validation for operations during JIT compilation
//! to catch errors early and provide better error messages.

use crate::infrastructure::ir::{Graph, Node, OpType};
use thiserror::Error;
use tracing::{debug, warn};

/// Errors that can occur during JIT validation.
#[derive(Debug, Error)]
pub enum ValidationError {
    /// Invalid number of inputs for an operation
    #[error("Operation {op:?} expects {expected} inputs but got {actual}")]
    InvalidInputCount { op: OpType, expected: usize, actual: usize },

    /// Invalid operation type
    #[error("Unknown or unsupported operation type: {op:?}")]
    UnsupportedOperation { op: OpType },
}

/// Validate a computation graph before JIT compilation.
///
/// This performs various checks to ensure the graph is valid for compilation:
/// - Operations have the correct number of inputs
/// - All operations are supported by the JIT compiler
/// - The graph structure is valid
pub fn validate_graph(graph: &Graph) -> Result<(), ValidationError> {
    debug!("Validating graph with {} nodes", graph.nodes().count());

    for (_id, node) in graph.nodes() {
        match node {
            Node::Parameter { .. } | Node::Constant(_) => {
                // These are always valid
            }
            Node::Operation { op, inputs } => {
                validate_operation(op, inputs)?;
            }
        }
    }

    debug!("Graph validation complete");
    Ok(())
}

/// Validate a single operation.
fn validate_operation(op: &OpType, inputs: &[crate::infrastructure::ir::NodeId]) -> Result<(), ValidationError> {
    // Batch operations have variable number of inputs
    let is_batch_op = matches!(
        op,
        OpType::NormalBatchLogPdf
            | OpType::GammaBatchLogPdf
            | OpType::BetaBatchLogPdf
            | OpType::UniformBatchLogPdf
            | OpType::ExponentialBatchLogPdf
    );

    if is_batch_op {
        // Batch operations need at least 2-3 inputs (parameters + at least one value)
        #[allow(clippy::match_same_arms)]
        let min_inputs = match op {
            OpType::NormalBatchLogPdf => 3,      // [values..., mean, std]
            OpType::GammaBatchLogPdf => 3,       // [values..., shape, rate]
            OpType::BetaBatchLogPdf => 3,        // [values..., alpha, beta]
            OpType::UniformBatchLogPdf => 3,     // [values..., low, high]
            OpType::ExponentialBatchLogPdf => 2, // [values..., rate]
            #[allow(clippy::unreachable)] // is_batch_op check above guarantees this is one of the batch ops
            _ => unreachable!("Already checked is_batch_op"),
        };

        if inputs.len() < min_inputs {
            return Err(ValidationError::InvalidInputCount {
                op: op.clone(),
                expected: min_inputs,
                actual: inputs.len(),
            });
        }
    } else {
        // Regular operations have fixed input counts
        let expected_inputs = op.num_inputs();
        let actual_inputs = inputs.len();

        if expected_inputs != actual_inputs {
            return Err(ValidationError::InvalidInputCount {
                op: op.clone(),
                expected: expected_inputs,
                actual: actual_inputs,
            });
        }
    }

    // Check if this is a supported operation
    if !is_supported_operation(op) {
        warn!("Unsupported operation type: {:?}", op);
        return Err(ValidationError::UnsupportedOperation { op: op.clone() });
    }

    Ok(())
}

/// Check if an operation is supported by the JIT compiler.
fn is_supported_operation(op: &OpType) -> bool {
    use OpType::{
        Abs, Add, BernoulliLogPmf, BetaBatchLogPdf, BetaLogPdf, BinomialLogPmf, CategoricalLogPmf, CauchyLogPdf, Cos,
        Div, Exp, ExponentialBatchLogPdf, ExponentialLogPdf, GammaBatchLogPdf, GammaLogPdf, GeometricLogPmf,
        HalfCauchyLogPdf, Inv, InverseGammaLogPdf, LaplaceLogPdf, Log, LogisticLogPdf, LognormalLogPdf, Max, Min, Mul,
        MulAdd, Neg, NegativeBinomialLogPmf, NormalBatchLogPdf, NormalLogPdf, PoissonLogPmf, Pow, Sin, Sqrt,
        StudentTLogPdf, Sub, Tan, UniformBatchLogPdf, UniformLogPdf,
    };

    #[allow(clippy::match_same_arms)]
    match op {
        // Unary operations
        Neg | Exp | Log | Sqrt | Inv | Sin | Cos | Tan | Abs => true,

        // Binary operations
        Add | Sub | Mul | Div | Pow | Max | Min => true,

        // Ternary operations
        MulAdd => true,

        // Distribution operations
        NormalLogPdf
        | BetaLogPdf
        | GammaLogPdf
        | UniformLogPdf
        | ExponentialLogPdf
        | InverseGammaLogPdf
        | HalfCauchyLogPdf
        | LaplaceLogPdf
        | CauchyLogPdf
        | StudentTLogPdf
        | LogisticLogPdf
        | LognormalLogPdf
        | BernoulliLogPmf
        | BinomialLogPmf
        | CategoricalLogPmf
        | GeometricLogPmf
        | NegativeBinomialLogPmf
        | PoissonLogPmf => true,

        // Batch distribution operations
        NormalBatchLogPdf | BetaBatchLogPdf | GammaBatchLogPdf | UniformBatchLogPdf | ExponentialBatchLogPdf => true,

        // Currently unsupported operations
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{GraphBuilder, NodeId};

    #[test]
    fn test_validate_simple_graph() {
        let mut builder = GraphBuilder::new();

        // Create a simple graph: y = exp(x) + 1
        let x = builder.add_parameter(0, crate::infrastructure::ir::Constraint::Unconstrained);
        let exp_x = builder.add_operation(OpType::Exp, vec![x]);
        let one = builder.add_constant(1.0);
        let _y = builder.add_operation(OpType::Add, vec![exp_x, one]);

        let graph = builder.build().unwrap();

        // Should validate successfully
        assert!(validate_graph(&graph).is_ok());
    }

    #[test]
    fn test_validate_invalid_input_count() {
        let mut builder = GraphBuilder::new();

        // Try to create Add with only one input (invalid)
        let _ = builder.add_parameter(0, crate::infrastructure::ir::Constraint::Unconstrained);

        // Manually create an invalid operation
        // Note: In practice, the builder should prevent this
        let _graph = builder.build().unwrap();

        // For this test, we'll validate a single operation directly
        let result = validate_operation(&OpType::Add, &[NodeId(0)]);
        assert!(result.is_err());

        if let Err(ValidationError::InvalidInputCount { op, expected, actual }) = result {
            assert_eq!(op, OpType::Add);
            assert_eq!(expected, 2);
            assert_eq!(actual, 1);
        } else {
            panic!("Expected InvalidInputCount error");
        }
    }
}
