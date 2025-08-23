//! NUTS integration using the safe compilation service.
//!
//! Memory-safe integration between NUTS and the JIT compiler with isolated execution contexts.

use crate::compilation::CompilationGraph;
use crate::infrastructure::ir::Graph;
use crate::orchestration::{SafeCompilationService, ServiceError};
use std::sync::Arc;
use tracing::{debug, info, instrument};

/// NUTS autodiff adapter using safe JIT compilation with memory isolation.
///
/// Each gradient computation gets a fresh execution context, ensuring
/// complete memory isolation and preventing JIT pointer corruption.
pub struct NUTSAdapter {
    service: Arc<SafeCompilationService>,
    /// Only store the compilation graph (pure data, safe to share)
    compilation_graph: Arc<CompilationGraph>,
    dimension: usize,
}

impl NUTSAdapter {
    /// Create a new NUTS adapter for the given computation graph.
    ///
    /// The graph should represent the log probability computation,
    /// with parameters as inputs and log probability as output.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if the graph cannot be compiled.
    #[instrument(skip(graph))]
    pub fn new(graph: &Graph, dimension: usize) -> Result<Self, ServiceError> {
        let service = Arc::new(SafeCompilationService::new_for_nuts());

        info!(dimension = dimension, "Compiling graph for NUTS");
        // Only compile to CompilationGraph (pure data), not to executable code
        let compilation_graph = service.compile_graph(graph)?;

        debug!("NUTS adapter ready with safe compilation graph");

        Ok(Self {
            service,
            compilation_graph,
            dimension,
        })
    }

    /// Compute log probability and gradient with memory isolation.
    ///
    /// Creates a fresh execution context for each computation, ensuring
    /// no shared JIT pointers and complete memory safety.
    ///
    /// Returns (`log_prob`, gradient) for the given parameters.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::ExecutionError` if execution fails.
    /// Returns `ServiceError::ValidationError` if parameter validation fails.
    #[instrument(skip(self, parameters), level = "trace")]
    pub fn log_prob_and_gradient(&self, parameters: &[f64]) -> Result<(f64, Vec<f64>), ServiceError> {
        debug_assert_eq!(parameters.len(), self.dimension, "Parameter dimension mismatch");

        // Use the new safe execution method that creates fresh contexts
        // This ensures memory isolation - no shared JIT pointers!
        let result = self.service.execute_safe(&self.compilation_graph, parameters)?;

        // Result format: [log_prob, grad_1, grad_2, ..., grad_n]
        debug_assert_eq!(result.len(), self.dimension + 1, "Unexpected output dimension");

        let log_prob = result[0];
        let gradient = result[1..].to_vec();

        debug!("Computed gradient with isolated execution context");

        Ok((log_prob, gradient))
    }

    /// Get the parameter dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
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
        #[allow(deprecated)]
        graph.add_output(sum);

        (graph, 2)
    }

    #[test]
    fn test_adapter_creation() {
        let (graph, dim) = create_test_graph();
        let adapter = NUTSAdapter::new(&graph, dim);
        assert!(adapter.is_ok());

        let adapter = adapter.unwrap();
        assert_eq!(adapter.dimension(), 2);
    }
}
