//! Computation tape for reverse-mode automatic differentiation.
//!
//! This module implements the fundamental reverse-mode AD infrastructure
//! optimized for probabilistic programming workloads.

use crate::autodiff::error::{AutodiffError, AutodiffResult};
use tracing::{instrument, trace};

/// Individual operation in the computation graph
#[derive(Clone, Debug)]
pub enum Operation {
    /// Input variable (leaf node in computation graph)
    Variable {
        /// Index of this variable in the tape
        index: usize,
    },

    /// Binary arithmetic operations
    Add {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Multiplication operation
    Multiply {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Subtraction operation
    Subtract {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Division operation
    Divide {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },

    /// Unary mathematical functions (critical for probability distributions)
    Exponential {
        /// Index of input value
        input_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Natural logarithm function
    Logarithm {
        /// Index of input value
        input_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Square root function
    SquareRoot {
        /// Index of input value
        input_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Power function with constant exponent
    Power {
        /// Index of base value
        base_idx: usize,
        /// Constant exponent for efficiency
        exponent: f64,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Sine function
    Sine {
        /// Index of input value
        input_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
    /// Cosine function
    Cosine {
        /// Index of input value
        input_idx: usize,
        /// Index where result is stored
        output_idx: usize,
    },
}

/// Types of binary operations
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOpType {
    /// Addition operation
    Add,
    /// Multiplication operation
    Multiply,
    /// Subtraction operation
    Subtract,
    /// Division operation
    Divide,
}

/// Types of unary operations
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum UnaryOpType {
    /// Exponential function
    Exp,
    /// Natural logarithm
    Ln,
    /// Square root
    Sqrt,
    /// Sine function
    Sin,
    /// Cosine function
    Cos,
    /// Power function with constant exponent
    Pow(f64),
}

/// Computation tape for reverse-mode automatic differentiation
///
/// Optimized for probabilistic programming workloads with efficient
/// memory usage and fast gradient computation.
pub struct ComputationTape {
    /// Operations recorded during forward pass
    operations: Vec<Operation>,
    /// Values computed during forward pass (for backward pass reference)
    values: Vec<f64>,
    /// Gradients computed during backward pass
    gradients: Vec<f64>,
    /// Input variable indices (parameters we want gradients for)
    input_variable_indices: Vec<usize>,
    /// Current tape position for new operations
    next_index: usize,
}

impl ComputationTape {
    /// Create new computation tape with pre-allocated capacity
    pub fn new() -> Self {
        Self::with_capacity(256) // Start with reasonable default
    }

    /// Create tape with specific capacity for performance optimization
    ///
    /// # Arguments
    /// * `capacity` - Initial capacity for operations and values
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            operations: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
            gradients: Vec::with_capacity(capacity),
            input_variable_indices: Vec::new(),
            next_index: 0,
        }
    }

    /// Create a new variable (parameter input)
    ///
    /// # Arguments
    /// * `value` - Initial value of the variable
    ///
    /// # Returns
    /// Index of the created variable in the tape
    ///
    /// # Errors
    /// Currently never returns an error, but Result type maintained for API consistency
    pub fn create_variable(&mut self, value: f64) -> AutodiffResult<usize> {
        let index = self.next_index;

        self.operations.push(Operation::Variable { index });
        self.values.push(value);
        self.gradients.push(0.0);
        self.input_variable_indices.push(index);
        self.next_index = self.next_index.saturating_add(1);

        Ok(index)
    }

    /// Create a variable for a constant (not an input parameter)
    ///
    /// This is used when constants need to be added to the computation graph
    /// but should not contribute to the gradient vector.
    ///
    /// # Arguments
    /// * `value` - Value of the constant
    ///
    /// # Returns
    /// Index of the created variable in the tape
    ///
    /// # Errors
    /// Currently never returns an error, but Result type maintained for API consistency
    pub fn create_constant_variable(&mut self, value: f64) -> AutodiffResult<usize> {
        let index = self.next_index;

        self.operations.push(Operation::Variable { index });
        self.values.push(value);
        self.gradients.push(0.0);
        // Note: do NOT add to input_variable_indices
        self.next_index = self.next_index.saturating_add(1);

        Ok(index)
    }

    /// Record a binary operation
    ///
    /// # Arguments
    /// * `op_type` - Type of binary operation
    /// * `left_idx` - Index of left operand
    /// * `right_idx` - Index of right operand
    /// * `result_value` - Computed result value
    ///
    /// # Returns
    /// Index where the result is stored
    ///
    /// # Errors
    /// Returns error if operand indices are invalid
    pub fn record_binary_op(
        &mut self,
        op_type: BinaryOpType,
        left_idx: usize,
        right_idx: usize,
        result_value: f64,
    ) -> AutodiffResult<usize> {
        self.validate_index(left_idx)?;
        self.validate_index(right_idx)?;

        let output_idx = self.next_index;

        let operation = match op_type {
            BinaryOpType::Add => Operation::Add {
                left_idx,
                right_idx,
                output_idx,
            },
            BinaryOpType::Multiply => Operation::Multiply {
                left_idx,
                right_idx,
                output_idx,
            },
            BinaryOpType::Subtract => Operation::Subtract {
                left_idx,
                right_idx,
                output_idx,
            },
            BinaryOpType::Divide => Operation::Divide {
                left_idx,
                right_idx,
                output_idx,
            },
        };

        self.operations.push(operation);
        self.values.push(result_value);
        self.gradients.push(0.0);
        self.next_index = self.next_index.saturating_add(1);

        Ok(output_idx)
    }

    /// Record a unary operation
    ///
    /// # Arguments
    /// * `op_type` - Type of unary operation
    /// * `input_idx` - Index of input operand
    /// * `result_value` - Computed result value
    ///
    /// # Returns
    /// Index where the result is stored
    ///
    /// # Errors
    /// Returns error if input index is invalid
    pub fn record_unary_op(
        &mut self,
        op_type: UnaryOpType,
        input_idx: usize,
        result_value: f64,
    ) -> AutodiffResult<usize> {
        self.validate_index(input_idx)?;

        let output_idx = self.next_index;

        let operation = match op_type {
            UnaryOpType::Exp => Operation::Exponential { input_idx, output_idx },
            UnaryOpType::Ln => Operation::Logarithm { input_idx, output_idx },
            UnaryOpType::Sqrt => Operation::SquareRoot { input_idx, output_idx },
            UnaryOpType::Sin => Operation::Sine { input_idx, output_idx },
            UnaryOpType::Cos => Operation::Cosine { input_idx, output_idx },
            UnaryOpType::Pow(exponent) => Operation::Power {
                base_idx: input_idx,
                exponent,
                output_idx,
            },
        };

        self.operations.push(operation);
        self.values.push(result_value);
        self.gradients.push(0.0);
        self.next_index = self.next_index.saturating_add(1);

        Ok(output_idx)
    }

    /// Compute gradients using reverse-mode automatic differentiation
    ///
    /// # Arguments
    /// * `output_idx` - Index of the output variable to compute gradients with respect to
    ///
    /// # Returns
    /// Gradients for all input variables
    ///
    /// # Errors
    /// Returns error if output index is invalid or gradient computation fails
    #[instrument(level = "trace", skip(self))]
    pub fn compute_gradients(&mut self, output_idx: usize) -> AutodiffResult<Vec<f64>> {
        self.validate_index(output_idx)?;

        // Initialize: gradient of output w.r.t. itself is 1.0
        self.gradients.fill(0.0);
        if let Some(grad) = self.gradients.get_mut(output_idx) {
            *grad = 1.0;
        }

        trace!("Starting backward pass from output {}", output_idx);

        // Backward pass: traverse operations in reverse order
        // Clone operations to avoid borrow checker issues
        let operations = self.operations.clone();
        for operation in operations.iter().rev() {
            self.backpropagate_operation(operation)?;
        }

        // Extract gradients for input variables only
        let result: Vec<f64> = self
            .input_variable_indices
            .iter()
            .map(|&idx| self.gradients.get(idx).copied().unwrap_or(0.0))
            .collect();

        trace!("Completed gradient computation: {:?}", result);
        Ok(result)
    }

    /// Backpropagate gradients through a single operation
    ///
    /// # Arguments
    /// * `operation` - The operation to backpropagate through
    ///
    /// # Errors
    /// Returns error if mathematical operation is invalid (e.g., division by zero)
    fn backpropagate_operation(&mut self, operation: &Operation) -> AutodiffResult<()> {
        match operation {
            Operation::Variable { .. } => {
                // Variables are leaves - no backpropagation needed
                Ok(())
            }

            Operation::Add {
                left_idx,
                right_idx,
                output_idx,
            } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                if let Some(left_grad) = self.gradients.get_mut(*left_idx) {
                    *left_grad += output_grad;
                }
                if let Some(right_grad) = self.gradients.get_mut(*right_idx) {
                    *right_grad += output_grad;
                }
                Ok(())
            }

            Operation::Multiply {
                left_idx,
                right_idx,
                output_idx,
            } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let left_val = self.values.get(*left_idx).copied().unwrap_or(0.0);
                let right_val = self.values.get(*right_idx).copied().unwrap_or(0.0);

                if let Some(left_grad) = self.gradients.get_mut(*left_idx) {
                    *left_grad += output_grad * right_val;
                }
                if let Some(right_grad) = self.gradients.get_mut(*right_idx) {
                    *right_grad += output_grad * left_val;
                }
                Ok(())
            }

            Operation::Subtract {
                left_idx,
                right_idx,
                output_idx,
            } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                if let Some(left_grad) = self.gradients.get_mut(*left_idx) {
                    *left_grad += output_grad;
                }
                if let Some(right_grad) = self.gradients.get_mut(*right_idx) {
                    *right_grad -= output_grad;
                }
                Ok(())
            }

            Operation::Divide {
                left_idx,
                right_idx,
                output_idx,
            } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let left_val = self.values.get(*left_idx).copied().unwrap_or(0.0);
                let right_val = self.values.get(*right_idx).copied().unwrap_or(0.0);

                if right_val.abs() < f64::EPSILON {
                    return Err(AutodiffError::DivisionByZero);
                }

                if let Some(left_grad) = self.gradients.get_mut(*left_idx) {
                    *left_grad += output_grad / right_val;
                }
                if let Some(right_grad) = self.gradients.get_mut(*right_idx) {
                    #[allow(clippy::suspicious_operation_groupings)]
                    let divisor = right_val * right_val;
                    *right_grad -= output_grad * left_val / divisor;
                }
                Ok(())
            }

            Operation::Exponential { input_idx, output_idx } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let output_val = self.values.get(*output_idx).copied().unwrap_or(0.0); // exp(input)

                if let Some(input_grad) = self.gradients.get_mut(*input_idx) {
                    *input_grad += output_grad * output_val;
                }
                Ok(())
            }

            Operation::Logarithm { input_idx, output_idx } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let input_val = self.values.get(*input_idx).copied().unwrap_or(0.0);

                if input_val <= 0.0 {
                    return Err(AutodiffError::InvalidLogarithm(input_val));
                }

                if let Some(input_grad) = self.gradients.get_mut(*input_idx) {
                    *input_grad += output_grad / input_val;
                }
                Ok(())
            }

            Operation::SquareRoot { input_idx, output_idx } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let output_val = self.values.get(*output_idx).copied().unwrap_or(0.0); // sqrt(input)

                if output_val.abs() < f64::EPSILON {
                    return Err(AutodiffError::InvalidSquareRootDerivative);
                }

                if let Some(input_grad) = self.gradients.get_mut(*input_idx) {
                    *input_grad += output_grad / (2.0 * output_val);
                }
                Ok(())
            }

            Operation::Power {
                base_idx,
                exponent,
                output_idx,
            } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let base_val = self.values.get(*base_idx).copied().unwrap_or(0.0);

                if *exponent != 0.0 {
                    if let Some(base_grad) = self.gradients.get_mut(*base_idx) {
                        *base_grad += output_grad * exponent * base_val.powf(exponent - 1.0);
                    }
                }
                Ok(())
            }

            Operation::Sine { input_idx, output_idx } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let input_val = self.values.get(*input_idx).copied().unwrap_or(0.0);

                if let Some(input_grad) = self.gradients.get_mut(*input_idx) {
                    *input_grad += output_grad * input_val.cos();
                }
                Ok(())
            }

            Operation::Cosine { input_idx, output_idx } => {
                let output_grad = self.gradients.get(*output_idx).copied().unwrap_or(0.0);
                let input_val = self.values.get(*input_idx).copied().unwrap_or(0.0);

                if let Some(input_grad) = self.gradients.get_mut(*input_idx) {
                    *input_grad -= output_grad * input_val.sin();
                }
                Ok(())
            }
        }
    }

    /// Clear tape for reuse (preserves allocated memory)
    pub fn clear(&mut self) {
        self.operations.clear();
        self.values.clear();
        self.gradients.clear();
        self.input_variable_indices.clear();
        self.next_index = 0;
    }

    /// Validate that an index is within bounds
    ///
    /// # Arguments
    /// * `index` - Index to validate
    ///
    /// # Errors
    /// Returns error if index is out of bounds
    const fn validate_index(&self, index: usize) -> AutodiffResult<()> {
        if index >= self.next_index {
            Err(AutodiffError::InvalidIndex {
                index,
                max_valid: self.next_index.saturating_sub(1),
            })
        } else {
            Ok(())
        }
    }
}

impl Default for ComputationTape {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_variable_creation() {
        let mut tape = ComputationTape::new();
        let idx = tape.create_variable(5.0).unwrap();
        assert_eq!(idx, 0);
        assert_relative_eq!(tape.values[idx], 5.0);
    }

    #[test]
    fn test_binary_operations() {
        let mut tape = ComputationTape::new();
        let x_idx = tape.create_variable(3.0).unwrap();
        let y_idx = tape.create_variable(4.0).unwrap();

        // Test addition
        let add_idx = tape.record_binary_op(BinaryOpType::Add, x_idx, y_idx, 7.0).unwrap();
        assert_relative_eq!(tape.values[add_idx], 7.0);

        // Test multiplication
        let mul_idx = tape
            .record_binary_op(BinaryOpType::Multiply, x_idx, y_idx, 12.0)
            .unwrap();
        assert_relative_eq!(tape.values[mul_idx], 12.0);
    }

    #[test]
    fn test_gradient_computation_simple() {
        let mut tape = ComputationTape::new();
        let x_idx = tape.create_variable(2.0).unwrap();
        let y_idx = tape.create_variable(3.0).unwrap();

        // Compute x + y
        let result_idx = tape.record_binary_op(BinaryOpType::Add, x_idx, y_idx, 5.0).unwrap();

        let gradients = tape.compute_gradients(result_idx).unwrap();
        assert_eq!(gradients.len(), 2);
        assert_relative_eq!(gradients[0], 1.0); // d(x+y)/dx = 1
        assert_relative_eq!(gradients[1], 1.0); // d(x+y)/dy = 1
    }

    #[test]
    fn test_gradient_computation_multiply() {
        let mut tape = ComputationTape::new();
        let x_idx = tape.create_variable(2.0).unwrap();
        let y_idx = tape.create_variable(3.0).unwrap();

        // Compute x * y
        let result_idx = tape
            .record_binary_op(BinaryOpType::Multiply, x_idx, y_idx, 6.0)
            .unwrap();

        let gradients = tape.compute_gradients(result_idx).unwrap();
        assert_eq!(gradients.len(), 2);
        assert_relative_eq!(gradients[0], 3.0); // d(x*y)/dx = y
        assert_relative_eq!(gradients[1], 2.0); // d(x*y)/dy = x
    }

    #[test]
    fn test_unary_operations() {
        let mut tape = ComputationTape::new();
        let x_idx = tape.create_variable(1.0).unwrap();

        // Test exponential
        let exp_idx = tape.record_unary_op(UnaryOpType::Exp, x_idx, 1.0_f64.exp()).unwrap();
        let gradients = tape.compute_gradients(exp_idx).unwrap();
        assert_relative_eq!(gradients[0], 1.0_f64.exp(), epsilon = 1e-10); // d(exp(x))/dx = exp(x)
    }

    #[test]
    fn test_chain_rule() {
        let mut tape = ComputationTape::new();
        let x_idx = tape.create_variable(2.0).unwrap();

        // Compute x^2 as x * x
        let x_squared_idx = tape
            .record_binary_op(BinaryOpType::Multiply, x_idx, x_idx, 4.0)
            .unwrap();

        let gradients = tape.compute_gradients(x_squared_idx).unwrap();
        assert_eq!(gradients.len(), 1);
        assert_relative_eq!(gradients[0], 4.0); // d(x^2)/dx = 2x = 2*2 = 4
    }
}
