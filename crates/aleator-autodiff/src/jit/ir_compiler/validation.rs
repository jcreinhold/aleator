//! JIT compilation validation using `OpType` methods.
//!
//! This module provides validation for operations during JIT compilation
//! to catch errors early and provide better error messages.

use crate::infrastructure::ir::{Expr, ExprId, Graph};
use thiserror::Error;
use tracing::{debug, warn};

/// Errors that can occur during JIT validation.
#[derive(Debug, Error)]
pub enum ValidationError {
    /// Invalid number of inputs for an operation
    #[error("Operation {op:?} expects {expected} inputs but got {actual}")]
    InvalidInputCount { op: Expr, expected: usize, actual: usize },

    /// Invalid operation type
    #[error("Unknown or unsupported operation type: {op:?}")]
    UnsupportedOperation { op: Expr },
}

/// Validate a computation graph before JIT compilation.
///
/// This performs various checks to ensure the graph is valid for compilation:
/// - Operations have the correct number of inputs
/// - All operations are supported by the JIT compiler
/// - The graph structure is valid
pub fn validate_graph(graph: &Graph) -> Result<(), ValidationError> {
    debug!("Validating graph with {} nodes", graph.node_count());

    for (node_id, expr) in graph.nodes() {
        #[allow(clippy::match_same_arms)]
        match expr {
            Expr::Parameter { .. } | Expr::Constant(_) => {
                // These are always valid
            }
            Expr::RandomVariable { .. } => {
                // RandomVariable nodes are handled during optimization passes
                // before JIT compilation, so they shouldn't appear here.
                // This is a placeholder for the migration period.
            }
            _ => {
                let inputs = graph.get_inputs(node_id);
                validate_operation(expr, inputs)?;
            }
        }
    }

    debug!("Graph validation complete");
    Ok(())
}

/// Validate a single operation.
fn validate_operation(expr: &Expr, inputs: &[ExprId]) -> Result<(), ValidationError> {
    // Batch operations have variable number of inputs
    let is_batch_op = matches!(
        expr,
        Expr::NormalBatchLogPdf
            | Expr::GammaBatchLogPdf
            | Expr::BetaBatchLogPdf
            | Expr::UniformBatchLogPdf
            | Expr::ExponentialBatchLogPdf
            | Expr::Sum
            | Expr::Product
    );

    if is_batch_op {
        // Batch operations need at least 2-3 inputs (parameters + at least one value)
        #[allow(clippy::match_same_arms)]
        let min_inputs = match expr {
            Expr::NormalBatchLogPdf => 3,      // [values..., mean, std]
            Expr::GammaBatchLogPdf => 3,       // [values..., shape, rate]
            Expr::BetaBatchLogPdf => 3,        // [values..., alpha, beta]
            Expr::UniformBatchLogPdf => 3,     // [values..., low, high]
            Expr::ExponentialBatchLogPdf => 2, // [values..., rate]
            Expr::Sum | Expr::Product => 2,    // At least 2 operands
            #[allow(clippy::unreachable)] // is_batch_op check above guarantees this is one of the batch ops
            _ => unreachable!("Already checked is_batch_op"),
        };

        if inputs.len() < min_inputs {
            return Err(ValidationError::InvalidInputCount {
                op: expr.clone(),
                expected: min_inputs,
                actual: inputs.len(),
            });
        }
    } else {
        // Regular operations have fixed input counts
        let expected_inputs = expr.expected_inputs();
        let actual_inputs = inputs.len();

        if expected_inputs != actual_inputs && expected_inputs != 0 {
            return Err(ValidationError::InvalidInputCount {
                op: expr.clone(),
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
fn is_supported_operation(expr: &Expr) -> bool {
    use Expr::{
        Abs, Add, Atan2, BernoulliLogPmf, BernoulliMarginalLogProb, BetaBatchLogPdf, BetaBinomialLogPmf,
        BetaGeometricLogPmf, BetaLogPdf, BinomialLogPmf, CategoricalLogPmf, CauchyLogPdf, ChiSquareLogPdf, Copysign,
        Cos, DiscreteUniformLogPmf, Div, Exp, ExponentialBatchLogPdf, ExponentialLogPdf, FDistributionLogPdf, Factor,
        GammaBatchLogPdf, GammaLogPdf, GammaPoissonMarginalLogPmf, GeometricLogPmf, HalfCauchyLogPdf, Inv,
        InverseGammaLogPdf, LaplaceLogPdf, Log, LogGamma, LogisticLogPdf, LognormalLogPdf, Max, Min, Mul, MulAdd,
        MultinomialLogPmf, Neg, NegativeBinomialLogPmf, NormalBatchLogPdf, NormalLogPdf, PoissonLogPmf, Pow, Product,
        Sin, Sqrt, StudentTLogPdf, StudentTMarginalLogPdf, Sub, Sum, Tan, UniformBatchLogPdf, UniformLogPdf,
        WeibullLogPdf,
    };

    #[allow(clippy::match_same_arms)]
    match expr {
        // Unary operations
        Neg | Exp | Log | Sqrt | Inv | Sin | Cos | Tan | Abs | LogGamma => true,

        // Binary operations
        Add | Sub | Mul | Div | Pow | Max | Min | Atan2 | Copysign => true,

        // Ternary operations
        MulAdd => true,

        // Batch operations (variable arity)
        Sum | Product => true,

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
    use crate::infrastructure::ir::{Constraint, ExprId, GraphBuilder};

    #[test]
    fn test_validate_simple_graph() {
        let mut builder = GraphBuilder::new();

        // Create a simple graph: y = exp(x) + 1
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let exp_x = builder.add_expression(Expr::Exp, vec![x]);
        let one = builder.add_expression(Expr::Constant(1.0), vec![]);
        let _y = builder.add_expression(Expr::Add, vec![exp_x, one]);

        let graph = builder.build().unwrap();

        // Should validate successfully
        assert!(validate_graph(&graph).is_ok());
    }

    #[test]
    fn test_validate_invalid_input_count() {
        let mut builder = GraphBuilder::new();

        // Try to create Add with only one input (invalid)
        let _ = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        // Manually create an invalid operation
        // Note: In practice, the builder should prevent this
        let _graph = builder.build().unwrap();

        // For this test, we'll validate a single operation directly
        let result = validate_operation(&Expr::Add, &[ExprId(0)]);
        assert!(result.is_err());

        if let Err(ValidationError::InvalidInputCount { op, expected, actual }) = result {
            assert_eq!(op, Expr::Add);
            assert_eq!(expected, 2);
            assert_eq!(actual, 1);
        } else {
            panic!("Expected InvalidInputCount error");
        }
    }
}
