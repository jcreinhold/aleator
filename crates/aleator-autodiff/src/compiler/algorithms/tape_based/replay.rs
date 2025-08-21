//! Tape replay for gradient computation.
//!
//! This module implements the backward pass that replays the tape
//! in reverse order to compute gradients via automatic differentiation.

use super::tape::{Operation, Tape};
use crate::compiler::shared::ir::{Constraint, NodeId, OpType};
use crate::infrastructure::errors::AutodiffError;
use fxhash::FxHashMap;

/// Replays tapes to compute gradients.
pub struct TapeReplayer {
    /// Reusable gradient storage to avoid allocations.
    #[allow(dead_code)] // Will be used for gradient caching optimization
    gradient_storage: FxHashMap<NodeId, f64>,
}

impl TapeReplayer {
    /// Create a new tape replayer.
    pub fn new() -> Self {
        Self {
            gradient_storage: FxHashMap::default(),
        }
    }

    /// Compute gradients by replaying the tape backwards.
    ///
    /// # Returns
    /// Returns `(log_probability, gradients)` tuple.
    ///
    /// # Errors
    /// Returns error if gradient computation fails.
    pub fn compute_gradients(&self, tape: &Tape, params: &[f64]) -> Result<(f64, Vec<f64>), AutodiffError> {
        if params.len() != tape.num_parameters {
            return Err(AutodiffError::Runtime(format!(
                "Parameter count mismatch: expected {}, got {}",
                tape.num_parameters,
                params.len()
            )));
        }

        // Initialize gradient storage
        let mut gradients = FxHashMap::default();

        // Seed gradients for output nodes
        let mut log_prob = 0.0;
        for &output_id in &tape.output_nodes {
            gradients.insert(output_id, 1.0);
            if let Some(&value) = tape.values.get(&output_id) {
                log_prob += value;
            }
        }

        // Replay operations in reverse order
        for op in tape.reverse_topological_order() {
            if let Some(&grad) = gradients.get(&op.output_id) {
                self.propagate_gradient(op, grad, &mut gradients, tape)?;
            }
        }

        // Collect parameter gradients with constraint adjustments
        let mut param_gradients = vec![0.0; tape.num_parameters];
        for (idx, &(node_id, constraint)) in &tape.parameters {
            if let Some(&grad) = gradients.get(&node_id) {
                param_gradients[*idx] = self.apply_constraint_gradient(grad, constraint, params[*idx]);
            }
        }

        Ok((log_prob, param_gradients))
    }

    /// Propagate gradient through an operation using the chain rule.
    fn propagate_gradient(
        &self,
        op: &Operation,
        output_grad: f64,
        gradients: &mut FxHashMap<NodeId, f64>,
        tape: &Tape,
    ) -> Result<(), AutodiffError> {
        // Get input values for gradient computation
        let input_values: Result<Vec<f64>, _> = op
            .inputs
            .iter()
            .map(|&id| {
                tape.get_value(id)
                    .ok_or_else(|| AutodiffError::Runtime(format!("Missing value for node {id:?}")))
            })
            .collect();
        let values = input_values?;

        // Compute gradients based on operation type
        match &op.op_type {
            OpType::Neg => {
                // d(-x)/dx = -1
                self.accumulate_gradient(gradients, op.inputs[0], -output_grad);
            }
            OpType::Add => {
                // d(x+y)/dx = 1, d(x+y)/dy = 1
                self.accumulate_gradient(gradients, op.inputs[0], output_grad);
                self.accumulate_gradient(gradients, op.inputs[1], output_grad);
            }
            OpType::Sub => {
                // d(x-y)/dx = 1, d(x-y)/dy = -1
                self.accumulate_gradient(gradients, op.inputs[0], output_grad);
                self.accumulate_gradient(gradients, op.inputs[1], -output_grad);
            }
            OpType::Mul => {
                // d(xy)/dx = y, d(xy)/dy = x
                self.accumulate_gradient(gradients, op.inputs[0], output_grad * values[1]);
                self.accumulate_gradient(gradients, op.inputs[1], output_grad * values[0]);
            }
            OpType::Div => {
                // d(x/y)/dx = 1/y, d(x/y)/dy = -x/y²
                self.accumulate_gradient(gradients, op.inputs[0], output_grad / values[1]);
                self.accumulate_gradient(
                    gradients,
                    op.inputs[1],
                    -output_grad * values[0] / (values[1] * values[1]),
                );
            }
            OpType::Exp => {
                // d(exp(x))/dx = exp(x)
                self.accumulate_gradient(gradients, op.inputs[0], output_grad * op.output_value);
            }
            OpType::Log => {
                // d(log(x))/dx = 1/x
                self.accumulate_gradient(gradients, op.inputs[0], output_grad / values[0]);
            }
            OpType::Sqrt => {
                // d(sqrt(x))/dx = 1/(2*sqrt(x))
                self.accumulate_gradient(gradients, op.inputs[0], output_grad / (2.0 * op.output_value));
            }
            OpType::Sin => {
                // d(sin(x))/dx = cos(x)
                self.accumulate_gradient(gradients, op.inputs[0], output_grad * values[0].cos());
            }
            OpType::Cos => {
                // d(cos(x))/dx = -sin(x)
                self.accumulate_gradient(gradients, op.inputs[0], -output_grad * values[0].sin());
            }
            OpType::Abs => {
                // d(|x|)/dx = sign(x)
                let sign = if values[0] > 0.0 {
                    1.0
                } else if values[0] < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                self.accumulate_gradient(gradients, op.inputs[0], output_grad * sign);
            }
            OpType::Pow => {
                // d(x^y)/dx = y*x^(y-1), d(x^y)/dy = x^y * log(x)
                let x = values[0];
                let y = values[1];
                self.accumulate_gradient(gradients, op.inputs[0], output_grad * y * x.powf(y - 1.0));
                self.accumulate_gradient(gradients, op.inputs[1], output_grad * op.output_value * x.ln());
            }
            _ => {
                // For unsupported operations, skip gradient propagation
                // Full implementation would handle all operation types
            }
        }

        Ok(())
    }

    /// Accumulate gradient for a node.
    fn accumulate_gradient(&self, gradients: &mut FxHashMap<NodeId, f64>, node_id: NodeId, grad: f64) {
        *gradients.entry(node_id).or_insert(0.0) += grad;
    }

    /// Apply constraint-specific gradient transformation.
    fn apply_constraint_gradient(&self, grad: f64, constraint: Constraint, unconstrained_value: f64) -> f64 {
        match constraint {
            Constraint::Positive => {
                // For exp transform: d/dx[f(exp(x))] = f'(exp(x)) * exp(x)
                // Plus Jacobian adjustment gradient: d/dx[x] = 1
                let constrained = unconstrained_value.exp();
                grad.mul_add(constrained, 1.0)
            }
            Constraint::UnitInterval => {
                // For sigmoid transform: d/dx[f(sigmoid(x))] = f'(sigmoid(x)) * sigmoid'(x)
                // Plus Jacobian adjustment: d/dx[log(s(x)) + log(1-s(x))] = 1 - 2*s(x)
                let sigmoid = 1.0 / (1.0 + (-unconstrained_value).exp());
                let sigmoid_deriv = sigmoid * (1.0 - sigmoid);
                grad.mul_add(sigmoid_deriv, 2.0f64.mul_add(-sigmoid, 1.0))
            }
            Constraint::Unconstrained => grad,
        }
    }
}

impl Default for TapeReplayer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::algorithms::tape_based::tape::TapeBuilder;

    #[test]
    fn test_simple_gradient() {
        let mut builder = TapeBuilder::new();

        // f(x) = x^2, so f'(x) = 2x
        let x = builder.parameter(0, Constraint::Unconstrained, 3.0);
        let x_squared = builder.operation(OpType::Mul, vec![x, x]).unwrap();
        builder.mark_output(x_squared);

        let tape = builder.build();
        let replayer = TapeReplayer::new();

        let (value, grads) = replayer.compute_gradients(&tape, &[3.0]).unwrap();

        // f(3) = 9
        assert!((value - 9.0).abs() < 1e-10);
        // f'(3) = 6
        assert!((grads[0] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_chain_rule() {
        let mut builder = TapeBuilder::new();

        // f(x) = exp(2x), so f'(x) = 2*exp(2x)
        let x = builder.parameter(0, Constraint::Unconstrained, 1.0);
        let two = builder.constant(2.0);
        let two_x = builder.operation(OpType::Mul, vec![two, x]).unwrap();
        let exp_two_x = builder.operation(OpType::Exp, vec![two_x]).unwrap();
        builder.mark_output(exp_two_x);

        let tape = builder.build();
        let replayer = TapeReplayer::new();

        let (value, grads) = replayer.compute_gradients(&tape, &[1.0]).unwrap();

        let expected_value = (2.0_f64).exp();
        let expected_grad = 2.0 * expected_value;

        assert!((value - expected_value).abs() < 1e-10);
        assert!((grads[0] - expected_grad).abs() < 1e-10);
    }
}
