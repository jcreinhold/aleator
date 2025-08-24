//! Safe gradient computation using the compilation service.
//!
//! Provides memory-safe gradient computation with JIT compilation and isolated execution contexts.

use crate::compilation::CompilationGraph;
use crate::infrastructure::ir::Graph;
use crate::orchestration::{CompilationService, DifferentiationMode, ServiceError};
use std::sync::Arc;
use tracing::{debug, info, instrument};

/// Gradient computer using JIT compilation with memory isolation.
///
/// Each gradient computation gets a fresh execution context, ensuring
/// complete memory isolation and preventing JIT pointer corruption.
/// This can be used by any gradient-based algorithm (NUTS, HMC, optimization, etc.).
pub struct GradientComputer {
    /// Thread-safe compilation service for gradient computation
    service: Arc<CompilationService>,
    /// Only store the compilation graph (pure data, safe to share)
    compilation_graph: Arc<CompilationGraph>,
    dimension: usize,
}

impl GradientComputer {
    /// Create a new gradient computer for the given computation graph.
    ///
    /// The graph should represent the log probability computation,
    /// with parameters as inputs and log probability as output.
    ///
    /// Uses reverse-mode differentiation by default, which is optimal
    /// for functions with many inputs and few outputs (typical for
    /// log probability computations).
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if the graph cannot be compiled.
    #[instrument(skip(graph))]
    pub fn new(graph: &Graph, dimension: usize) -> Result<Self, ServiceError> {
        // Default to reverse mode (optimal for gradient-based sampling)
        let service = Arc::new(CompilationService::new_reverse_mode());
        info!(
            dimension = dimension,
            mode = "reverse",
            "Using reverse-mode differentiation"
        );

        info!(dimension = dimension, "Compiling computation graph");
        // Only compile to CompilationGraph (pure data), not to executable code
        let compilation_graph = service.compile_graph(graph)?;

        debug!("Gradient computer ready with safe compilation graph");

        Ok(Self {
            service,
            compilation_graph,
            dimension,
        })
    }

    /// Compute log probability, gradient, and constrained parameters with memory isolation.
    ///
    /// Creates a fresh execution context for each computation, ensuring
    /// no shared JIT pointers and complete memory safety.
    ///
    /// Returns a `ComputationResult` containing log probability, gradients, and constrained parameters.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::ExecutionError` if execution fails.
    /// Returns `ServiceError::ValidationError` if parameter validation fails.
    #[instrument(skip(self, parameters), level = "trace")]
    pub fn compute(&self, parameters: &[f64]) -> Result<crate::api::ComputationResult, ServiceError> {
        debug_assert_eq!(parameters.len(), self.dimension, "Parameter dimension mismatch");

        // Use the new safe execution method that creates fresh contexts
        // This ensures memory isolation - no shared JIT pointers!
        let result = self.service.execute_safe(&self.compilation_graph, parameters)?;

        // Result format: [log_prob, grad_1, grad_2, ..., grad_n, constrained_1, constrained_2, ..., constrained_n]
        let expected_len = 1 + 2 * self.dimension; // log_prob + gradients + constrained
        debug_assert_eq!(result.len(), expected_len, "Unexpected output dimension");

        let log_prob = result[0];
        let gradient = result[1..=self.dimension].to_vec();
        let constrained = result[(self.dimension + 1)..].to_vec();

        debug!("Computed gradient and constrained parameters with isolated execution context");

        Ok(crate::api::ComputationResult::new(log_prob, gradient, constrained))
    }

    /// Get the parameter dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Create a new gradient computer with explicit mode selection.
    ///
    /// Use this to choose between forward and reverse mode differentiation.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if the graph cannot be compiled.
    #[instrument(skip(graph))]
    pub fn new_with_mode(graph: &Graph, dimension: usize, mode: DifferentiationMode) -> Result<Self, ServiceError> {
        let service = match mode {
            DifferentiationMode::Forward => {
                info!(dimension = dimension, "Using forward-mode differentiation");
                Arc::new(CompilationService::new_forward_mode())
            }
            DifferentiationMode::Reverse => {
                info!(dimension = dimension, "Using reverse-mode differentiation");
                Arc::new(CompilationService::new_reverse_mode())
            }
        };

        info!(dimension = dimension, "Compiling graph with {:?} mode", mode);
        let compilation_graph = service.compile_graph(graph)?;

        debug!("Gradient computer ready with safe compilation graph ({:?} mode)", mode);

        Ok(Self {
            service,
            compilation_graph,
            dimension,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, Graph, Node, NodeId, OpType};

    fn create_test_graph() -> (Graph, usize) {
        let mut graph = Graph::new();

        // Simple graph: f(x, y) = x^2 + y^2
        // Create parameter nodes
        let x = NodeId(0);
        let y = NodeId(1);
        graph.add_node(
            x,
            Node::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
        );
        graph.add_node(
            y,
            Node::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
        );

        // Create operation nodes for x^2 and y^2
        let x_squared = NodeId(2);
        graph.add_node(
            x_squared,
            Node::Operation {
                op: OpType::Mul,
                inputs: vec![x, x],
            },
        );

        let y_squared = NodeId(3);
        graph.add_node(
            y_squared,
            Node::Operation {
                op: OpType::Mul,
                inputs: vec![y, y],
            },
        );

        // Create sum node
        let sum = NodeId(4);
        graph.add_node(
            sum,
            Node::Operation {
                op: OpType::Add,
                inputs: vec![x_squared, y_squared],
            },
        );

        // Mark sum as output
        graph.mark_as_direct_output(sum);

        (graph, 2)
    }

    #[test]
    fn test_gradient_computer_creation() {
        let (graph, dim) = create_test_graph();
        let adapter = GradientComputer::new(&graph, dim);
        assert!(adapter.is_ok());

        let adapter = adapter.unwrap();
        assert_eq!(adapter.dimension(), 2);
    }
}
