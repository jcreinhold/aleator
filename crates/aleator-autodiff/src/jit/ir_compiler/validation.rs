//! JIT compilation validation using `OpType` methods.
//!
//! This module provides validation for operations during JIT compilation
//! to catch errors early and provide better error messages.

use crate::infrastructure::ir::{Expr, Graph, Node, OpType};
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
            Node::Computation { expression, inputs } => {
                validate_operation(expression, inputs)?;
            }
            Node::RandomVariable { .. } => {
                // RandomVariable nodes are handled during optimization passes
                // before JIT compilation, so they shouldn't appear here.
                // This is a placeholder for the migration period.
            }
        }
    }

    debug!("Graph validation complete");
    Ok(())
}

/// Validate a single operation.
fn validate_operation(expr: &Expr, inputs: &[crate::infrastructure::ir::NodeId]) -> Result<(), ValidationError> {
    // Batch operations have variable number of inputs
    let is_batch_op = matches!(
        expr,
        OpType::NormalBatchLogPdf
            | OpType::GammaBatchLogPdf
            | OpType::BetaBatchLogPdf
            | OpType::UniformBatchLogPdf
            | OpType::ExponentialBatchLogPdf
    );

    if is_batch_op {
        // Batch operations need at least 2-3 inputs (parameters + at least one value)
        #[allow(clippy::match_same_arms)]
        let min_inputs = match expr {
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
    if !is_supported_operation(expr) {
        warn!("Unsupported operation type: {:?}", expr);
        return Err(ValidationError::UnsupportedOperation { op: expr.clone() });
    }

    Ok(())
}

/// Check if an operation is supported by the JIT compiler.
fn is_supported_operation(op: &OpType) -> bool {
    use OpType::{
        Abs, Add, Atan2, BernoulliLogPmf, BernoulliMarginalLogProb, BetaBatchLogPdf, BetaBinomialLogPmf,
        BetaGeometricLogPmf, BetaLogPdf, BinomialLogPmf, CategoricalLogPmf, CauchyLogPdf, ChiSquareLogPdf, Copysign,
        Cos, DiscreteUniformLogPmf, Div, Exp, ExponentialBatchLogPdf, ExponentialLogPdf, FDistributionLogPdf, Factor,
        GammaBatchLogPdf, GammaLogPdf, GammaPoissonMarginalLogPmf, GeometricLogPmf, HalfCauchyLogPdf, Inv,
        InverseGammaLogPdf, LaplaceLogPdf, Log, LogGamma, LogisticLogPdf, LognormalLogPdf, Max, Min, Mul, MulAdd,
        MultinomialLogPmf, Neg, NegativeBinomialLogPmf, NormalBatchLogPdf, NormalLogPdf, PoissonLogPmf, Pow, Sin, Sqrt,
        StudentTLogPdf, StudentTMarginalLogPdf, Sub, Tan, UniformBatchLogPdf, UniformLogPdf, WeibullLogPdf,
    };

    #[allow(clippy::match_same_arms)]
    match op {
        // Unary operations
        Neg | Exp | Log | Sqrt | Inv | Sin | Cos | Tan | Abs | LogGamma => true,

        // Binary operations
        Add | Sub | Mul | Div | Pow | Max | Min | Atan2 | Copysign => true,

        // Ternary operations
        MulAdd => true,

        // Continuous distribution operations
        NormalLogPdf | BetaLogPdf | GammaLogPdf | UniformLogPdf | ExponentialLogPdf | InverseGammaLogPdf
        | HalfCauchyLogPdf | LaplaceLogPdf | CauchyLogPdf | StudentTLogPdf | LogisticLogPdf | LognormalLogPdf
        | ChiSquareLogPdf | FDistributionLogPdf | WeibullLogPdf => true,

        // Discrete distribution operations
        BernoulliLogPmf
        | BinomialLogPmf
        | CategoricalLogPmf
        | DiscreteUniformLogPmf
        | GeometricLogPmf
        | NegativeBinomialLogPmf
        | PoissonLogPmf => true,

        // Marginalized distribution operations
        BetaBinomialLogPmf
        | GammaPoissonMarginalLogPmf
        | BetaGeometricLogPmf
        | BernoulliMarginalLogProb
        | StudentTMarginalLogPdf => true,

        // Batch distribution operations
        NormalBatchLogPdf | BetaBatchLogPdf | GammaBatchLogPdf | UniformBatchLogPdf | ExponentialBatchLogPdf => true,

        // Special operations
        Factor => true,

        // Currently unsupported operations (require vector support)
        MultinomialLogPmf => false,

        // Catch-all for any new operations not explicitly handled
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
        let exp_x = builder.add_expression(OpType::Exp, vec![x]);
        let one = builder.add_constant(1.0);
        let _y = builder.add_expression(OpType::Add, vec![exp_x, one]);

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
        let result = validate_operation(&Expr::Math(crate::infrastructure::ir::MathOp::Add), &[NodeId(0)]);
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
