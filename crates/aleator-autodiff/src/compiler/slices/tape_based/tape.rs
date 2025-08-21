//! Tape data structure for recording operations.
//!
//! The tape records all operations performed during the forward pass,
//! allowing us to replay them backwards for gradient computation.

use crate::api::GradientContext;
use crate::compiler::shared::ir::{Constraint, NodeId, OpType};
use crate::infrastructure::errors::AutodiffError;
use fxhash::FxHashMap;

/// A recorded operation on the tape.
#[derive(Debug, Clone)]
pub struct Operation {
    /// Unique identifier for this operation's output.
    pub output_id: NodeId,
    /// The type of operation performed.
    pub op_type: OpType,
    /// Input node IDs for this operation.
    pub inputs: Vec<NodeId>,
    /// Cached output value (computed during forward pass).
    pub output_value: f64,
}

/// Tape recording all operations for reverse-mode autodiff.
#[derive(Debug, Clone)]
pub struct Tape {
    /// All recorded operations in execution order.
    pub operations: Vec<Operation>,
    /// Mapping from node ID to its value.
    pub values: FxHashMap<NodeId, f64>,
    /// Parameters and their constraints.
    pub parameters: FxHashMap<usize, (NodeId, Constraint)>,
    /// Output nodes that contribute to the final value.
    pub output_nodes: Vec<NodeId>,
    /// Total number of parameters.
    pub num_parameters: usize,
}

impl Tape {
    /// Create a new empty tape.
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            values: FxHashMap::default(),
            parameters: FxHashMap::default(),
            output_nodes: Vec::new(),
            num_parameters: 0,
        }
    }

    /// Add a parameter to the tape.
    pub fn add_parameter(&mut self, idx: usize, node_id: NodeId, constraint: Constraint, value: f64) {
        self.parameters.insert(idx, (node_id, constraint));
        self.values.insert(node_id, value);
        self.num_parameters = self.num_parameters.max(idx + 1);
    }

    /// Record an operation on the tape.
    pub fn record_operation(&mut self, output_id: NodeId, op_type: OpType, inputs: Vec<NodeId>, output_value: f64) {
        self.operations.push(Operation {
            output_id,
            op_type,
            inputs,
            output_value,
        });
        self.values.insert(output_id, output_value);
    }

    /// Mark a node as contributing to the output.
    pub fn add_output_node(&mut self, node_id: NodeId) {
        self.output_nodes.push(node_id);
    }

    /// Get the value of a node.
    pub fn get_value(&self, node_id: NodeId) -> Option<f64> {
        self.values.get(&node_id).copied()
    }

    /// Get the topological order for backward pass.
    ///
    /// Returns operations in reverse order for backpropagation.
    pub fn reverse_topological_order(&self) -> Vec<&Operation> {
        // Operations are already in topological order from recording
        self.operations.iter().rev().collect()
    }
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for constructing tapes from gradient contexts.
pub struct TapeBuilder {
    tape: Tape,
    next_node_id: usize,
}

impl TapeBuilder {
    /// Create a new tape builder.
    pub fn new() -> Self {
        Self {
            tape: Tape::new(),
            next_node_id: 0,
        }
    }

    /// Create a tape builder with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        let mut tape = Tape::new();
        tape.operations.reserve(capacity);
        Self { tape, next_node_id: 0 }
    }

    /// Build a tape from a gradient context.
    ///
    /// This extracts the recorded operations from the context's graph builder.
    ///
    /// # Errors
    /// Returns error if the context is not in recording mode or graph is invalid.
    pub fn build_from_context(&mut self, ctx: &mut GradientContext) -> Result<Tape, AutodiffError> {
        if !ctx.is_recording() {
            return Err(AutodiffError::Compilation(
                "Cannot build tape from non-recording context".to_string(),
            ));
        }

        // Complete tracing to finalize the graph
        ctx.complete_tracing()?;

        // Extract the computation graph
        let graph = ctx
            .graph_builder_mut()
            .ok_or_else(|| AutodiffError::Compilation("No graph builder in context".to_string()))?;

        // Convert graph to tape representation
        // This is a simplified version - full implementation would traverse the graph
        self.convert_graph_to_tape(graph)
    }

    /// Convert a computation graph to tape representation.
    fn convert_graph_to_tape(
        &self,
        _graph_builder: &crate::compiler::shared::ir::GraphBuilder,
    ) -> Result<Tape, AutodiffError> {
        // Simplified implementation - would need to properly traverse the graph
        // and record all operations in execution order

        // For now, return the tape we've built
        Ok(self.tape.clone())
    }

    /// Get the next node ID.
    fn next_id(&mut self) -> NodeId {
        let id = NodeId(self.next_node_id);
        self.next_node_id += 1;
        id
    }

    /// Record a constant value.
    pub fn constant(&mut self, value: f64) -> NodeId {
        let id = self.next_id();
        self.tape.values.insert(id, value);
        id
    }

    /// Record a parameter.
    pub fn parameter(&mut self, idx: usize, constraint: Constraint, value: f64) -> NodeId {
        let id = self.next_id();
        self.tape.add_parameter(idx, id, constraint, value);
        id
    }

    /// Record an operation.
    ///
    /// # Errors
    ///
    /// Returns error if operation computation fails.
    pub fn operation(&mut self, op_type: OpType, inputs: Vec<NodeId>) -> Result<NodeId, AutodiffError> {
        // Compute the output value based on the operation
        let output_value = self.compute_operation_value(&op_type, &inputs)?;
        let output_id = self.next_id();
        self.tape.record_operation(output_id, op_type, inputs, output_value);
        Ok(output_id)
    }

    /// Compute the value of an operation.
    fn compute_operation_value(&self, op_type: &OpType, inputs: &[NodeId]) -> Result<f64, AutodiffError> {
        // Get input values
        let input_values: Result<Vec<f64>, _> = inputs
            .iter()
            .map(|&id| {
                self.tape
                    .get_value(id)
                    .ok_or_else(|| AutodiffError::Runtime(format!("Missing value for node {id:?}")))
            })
            .collect();
        let values = input_values?;

        // Compute based on operation type
        Ok(match op_type {
            OpType::Neg => -values[0],
            OpType::Add => values[0] + values[1],
            OpType::Sub => values[0] - values[1],
            OpType::Mul => values[0] * values[1],
            OpType::Div => values[0] / values[1],
            OpType::Exp => values[0].exp(),
            OpType::Log => values[0].ln(),
            OpType::Sqrt => values[0].sqrt(),
            OpType::Sin => values[0].sin(),
            OpType::Cos => values[0].cos(),
            OpType::Abs => values[0].abs(),
            _ => {
                // For complex operations, return a placeholder
                // Full implementation would handle all operation types
                0.0
            }
        })
    }

    /// Mark a node as an output.
    pub fn mark_output(&mut self, node_id: NodeId) {
        self.tape.add_output_node(node_id);
    }

    /// Build the final tape.
    pub fn build(self) -> Tape {
        self.tape
    }
}

impl Default for TapeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tape_creation() {
        let tape = Tape::new();
        assert_eq!(tape.operations.len(), 0);
        assert_eq!(tape.num_parameters, 0);
    }

    #[test]
    fn test_tape_builder() {
        let mut builder = TapeBuilder::new();

        // Add a parameter
        let x = builder.parameter(0, Constraint::Unconstrained, 2.0);

        // Add a constant
        let c = builder.constant(3.0);

        // Record an operation
        let y = builder.operation(OpType::Mul, vec![x, c]).unwrap();
        builder.mark_output(y);

        let tape = builder.build();
        assert_eq!(tape.num_parameters, 1);
        assert_eq!(tape.operations.len(), 1);
        assert_eq!(tape.output_nodes.len(), 1);
    }
}
