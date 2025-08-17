//! Debug utilities for computation graphs

use super::graph::ComputationGraph;
use super::nodes::{Constraint, Node};
use std::fmt::Write;

impl ComputationGraph {
    /// Generate a Mermaid diagram representation of the graph
    ///
    /// # Panics
    /// Panics if writing to the string buffer fails (which should never happen
    /// for `String::write` operations).
    pub fn to_mermaid(&self) -> String {
        let mut output = String::new();
        writeln!(&mut output, "```mermaid").unwrap();
        writeln!(&mut output, "graph TD").unwrap();

        // Add nodes
        for (node_id, node) in self.nodes() {
            let label = match node {
                Node::Parameter { idx, constraint } => {
                    let constraint_str = match constraint {
                        Constraint::Unconstrained => "",
                        Constraint::Positive => " [+]",
                        Constraint::UnitInterval => " [0,1]",
                    };
                    format!("P{idx}{constraint_str}")
                }
                Node::Constant(val) => format!("{val:.2}"),
                Node::Operation { op, .. } => format!("{op:?}").split('{').next().unwrap().to_string(),
            };

            let shape = match node {
                Node::Parameter { .. } => "([{}])",
                Node::Constant(_) => "[{}]",
                Node::Operation { .. } => "{{{{{}}}}}",
            };

            writeln!(&mut output, "    N{}{}", node_id.0, shape.replace("{}", &label)).unwrap();
        }

        // Add edges
        for (node_id, node) in self.nodes() {
            if let Node::Operation { inputs, .. } = node {
                for (i, &input) in inputs.iter().enumerate() {
                    writeln!(&mut output, "    N{} -->|{}| N{}", input.0, i, node_id.0).unwrap();
                }
            }
        }

        writeln!(&mut output, "```").unwrap();
        output
    }

    /// Generate an ASCII representation of the graph
    pub fn to_ascii(&self) -> String {
        let mut output = String::new();
        writeln!(&mut output, "=== Computation Graph ===").unwrap();
        writeln!(&mut output, "Nodes: {}", self.num_nodes()).unwrap();
        writeln!(&mut output, "Parameters: {}", self.num_parameters()).unwrap();
        writeln!(&mut output).unwrap();

        // Nodes are already in ID order from the iterator
        for (node_id, node) in self.nodes() {
            write!(&mut output, "Node {}: ", node_id.0).unwrap();
            match node {
                Node::Parameter { idx, constraint } => {
                    writeln!(&mut output, "Parameter[{idx}] constraint={constraint:?}").unwrap();
                }
                Node::Constant(val) => {
                    writeln!(&mut output, "Constant({val})").unwrap();
                }
                Node::Operation { op, inputs } => {
                    write!(&mut output, "Op[{op:?}]").unwrap();
                    write!(&mut output, " inputs=[").unwrap();
                    for (i, &input) in inputs.iter().enumerate() {
                        if i > 0 {
                            write!(&mut output, ", ").unwrap();
                        }
                        write!(&mut output, "N{}", input.0).unwrap();
                    }
                    writeln!(&mut output, "]").unwrap();
                }
            }
        }

        // Show dependency order
        if let Ok(order) = self.topological_order() {
            writeln!(&mut output, "\nExecution order:").unwrap();
            for (i, &node_id) in order.iter().enumerate() {
                if i > 0 {
                    write!(&mut output, " -> ").unwrap();
                }
                write!(&mut output, "N{}", node_id.0).unwrap();
            }
            writeln!(&mut output).unwrap();
        }

        output
    }
}
