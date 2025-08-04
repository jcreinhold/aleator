//! Variable type for tracked computation in automatic differentiation.
//!
//! This module provides the main user-facing type for building differentiable
//! computations. Variables track operations on a computation tape and support
//! common mathematical operations needed for probability distributions.

use crate::autodiff::error::{AutodiffError, AutodiffResult};
use crate::autodiff::tape::{BinaryOpType, ComputationTape, UnaryOpType};
use std::cell::RefCell;
use std::rc::Rc;
use tracing::{trace, warn};

/// A tracked variable that records operations on a computation tape
///
/// This is the core type users work with during forward pass. All mathematical
/// operations are recorded on the tape for later gradient computation.
#[derive(Clone)]
pub struct Variable {
    /// The current value
    value: f64,
    /// Index in the computation tape
    tape_index: usize,
    /// Reference to the computation tape
    tape: Rc<RefCell<ComputationTape>>,
    /// Whether this variable is tracked (not a constant)
    is_tracked: bool,
}

impl Variable {
    /// Create a new variable (parameter input)
    ///
    /// # Arguments
    /// * `value` - Initial value of the variable
    /// * `tape` - Shared reference to the computation tape
    ///
    /// # Returns
    /// A new tracked variable
    ///
    /// # Errors
    /// Returns error if variable creation fails on the tape
    pub fn new(value: f64, tape: Rc<RefCell<ComputationTape>>) -> AutodiffResult<Self> {
        let tape_index = {
            let mut tape_mut = tape.borrow_mut();
            tape_mut.create_variable(value)?
        };

        Ok(Self {
            value,
            tape_index,
            tape,
            is_tracked: true,
        })
    }

    /// Create a constant (not tracked in computation graph)
    ///
    /// Constants don't participate in gradient computation but can be used
    /// in operations with tracked variables.
    ///
    /// # Arguments
    /// * `value` - Value of the constant
    ///
    /// # Returns
    /// A constant variable
    pub fn constant(value: f64) -> Self {
        // Constants use a dummy tape - they don't participate in gradient computation
        let dummy_tape = Rc::new(RefCell::new(ComputationTape::new()));
        Self {
            value,
            tape_index: 0, // Not used for constants
            tape: dummy_tape,
            is_tracked: false,
        }
    }

    /// Get the current value
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// Get the tape index
    pub(crate) const fn tape_index(&self) -> usize {
        self.tape_index
    }

    // Note: tape() method removed as it's unused
    // If needed in the future, uncomment:
    // pub(crate) fn tape(&self) -> &Rc<RefCell<ComputationTape>> {
    //     &self.tape
    // }

    /// Check if this variable is tracked (not a constant)
    pub const fn is_tracked(&self) -> bool {
        self.is_tracked
    }

    /// Record a binary operation and create result variable
    ///
    /// # Arguments
    /// * `other` - Right operand
    /// * `op_type` - Type of binary operation
    ///
    /// # Returns
    /// New variable representing the result
    ///
    /// # Errors
    /// Returns error if operation fails or creates invalid result
    fn binary_op(&self, other: &Self, op_type: BinaryOpType) -> AutodiffResult<Self> {
        // If both are constants, just compute the result
        if !self.is_tracked && !other.is_tracked {
            let result_value = match op_type {
                BinaryOpType::Add => self.value + other.value,
                BinaryOpType::Multiply => self.value * other.value,
                BinaryOpType::Subtract => self.value - other.value,
                BinaryOpType::Divide => {
                    trace!("Division operation: {} / {}", self.value, other.value);
                    if other.value.abs() < f64::EPSILON {
                        warn!("Division by zero detected: divisor = {}", other.value);
                        return Err(AutodiffError::DivisionByZero);
                    }
                    self.value / other.value
                }
            };
            return Ok(Self::constant(result_value));
        }

        // At least one is tracked - use the shared tape or create variables as needed
        let (result_tape, left_idx, right_idx) = if self.is_tracked && other.is_tracked {
            // Both tracked - verify they use the same tape
            if !Rc::ptr_eq(&self.tape, &other.tape) {
                return Err(AutodiffError::InvalidInput {
                    message: "Cannot perform operations on variables from different tapes".to_string(),
                });
            }
            (Rc::clone(&self.tape), self.tape_index, other.tape_index)
        } else if self.is_tracked {
            // Self is tracked, other is constant - add constant to tape
            let mut tape_mut = self.tape.borrow_mut();
            let other_idx = tape_mut.create_constant_variable(other.value)?;
            drop(tape_mut);
            (Rc::clone(&self.tape), self.tape_index, other_idx)
        } else {
            // Other is tracked, self is constant - add constant to tape
            let mut tape_mut = other.tape.borrow_mut();
            let self_idx = tape_mut.create_constant_variable(self.value)?;
            drop(tape_mut);
            (Rc::clone(&other.tape), self_idx, other.tape_index)
        };

        let result_value = match op_type {
            BinaryOpType::Add => self.value + other.value,
            BinaryOpType::Multiply => self.value * other.value,
            BinaryOpType::Subtract => self.value - other.value,
            BinaryOpType::Divide => {
                trace!("Division operation (tracked): {} / {}", self.value, other.value);
                if other.value.abs() < f64::EPSILON {
                    warn!("Division by zero detected (tracked): divisor = {}", other.value);
                    return Err(AutodiffError::DivisionByZero);
                }
                self.value / other.value
            }
        };

        let mut tape_mut = result_tape.borrow_mut();
        let result_index = tape_mut.record_binary_op(op_type, left_idx, right_idx, result_value)?;
        drop(tape_mut);

        Ok(Self {
            value: result_value,
            tape_index: result_index,
            tape: result_tape,
            is_tracked: true,
        })
    }

    /// Record a unary operation and create result variable
    ///
    /// # Arguments
    /// * `op_type` - Type of unary operation
    ///
    /// # Returns
    /// New variable representing the result
    ///
    /// # Errors
    /// Returns error if operation fails or creates invalid result
    fn unary_op(&self, op_type: UnaryOpType) -> AutodiffResult<Self> {
        let result_value = match op_type {
            UnaryOpType::Exp => self.value.exp(),
            UnaryOpType::Ln => {
                if self.value <= 0.0 {
                    return Err(AutodiffError::InvalidLogarithm(self.value));
                }
                self.value.ln()
            }
            UnaryOpType::Sqrt => {
                if self.value < 0.0 {
                    return Err(AutodiffError::InvalidSquareRoot(self.value));
                }
                self.value.sqrt()
            }
            UnaryOpType::Sin => self.value.sin(),
            UnaryOpType::Cos => self.value.cos(),
            UnaryOpType::Pow(exponent) => self.value.powf(exponent),
        };

        // If this is a constant, just return a constant result
        if !self.is_tracked {
            return Ok(Self::constant(result_value));
        }

        // Otherwise, record the operation on the existing tape
        let (use_tape, input_idx) = (Rc::clone(&self.tape), self.tape_index);

        let mut tape_mut = use_tape.borrow_mut();
        let result_index = tape_mut.record_unary_op(op_type, input_idx, result_value)?;
        drop(tape_mut);

        Ok(Self {
            value: result_value,
            tape_index: result_index,
            tape: use_tape,
            is_tracked: true,
        })
    }

    /// Mathematical functions for probability distributions
    /// Exponential function
    ///
    /// # Returns
    /// Variable representing e^self
    ///
    /// # Errors
    /// Returns error if computation fails
    pub fn exp(self) -> AutodiffResult<Self> {
        self.unary_op(UnaryOpType::Exp)
    }

    /// Natural logarithm
    ///
    /// # Returns
    /// Variable representing ln(self)
    ///
    /// # Errors
    /// Returns error if self <= 0
    pub fn ln(self) -> AutodiffResult<Self> {
        self.unary_op(UnaryOpType::Ln)
    }

    /// Square root
    ///
    /// # Returns
    /// Variable representing sqrt(self)
    ///
    /// # Errors
    /// Returns error if self < 0
    pub fn sqrt(self) -> AutodiffResult<Self> {
        self.unary_op(UnaryOpType::Sqrt)
    }

    /// Sine function
    ///
    /// # Returns
    /// Variable representing sin(self)
    ///
    /// # Errors
    /// Returns error if computation fails
    pub fn sin(self) -> AutodiffResult<Self> {
        self.unary_op(UnaryOpType::Sin)
    }

    /// Cosine function
    ///
    /// # Returns
    /// Variable representing cos(self)
    ///
    /// # Errors
    /// Returns error if computation fails
    pub fn cos(self) -> AutodiffResult<Self> {
        self.unary_op(UnaryOpType::Cos)
    }

    /// Power function with f64 exponent
    ///
    /// # Arguments
    /// * `exponent` - The exponent
    ///
    /// # Returns
    /// Variable representing self^exponent
    ///
    /// # Errors
    /// Returns error if computation fails
    pub fn powf(self, exponent: f64) -> AutodiffResult<Self> {
        self.unary_op(UnaryOpType::Pow(exponent))
    }

    /// Power function with integer exponent
    ///
    /// # Arguments
    /// * `exponent` - The integer exponent
    ///
    /// # Returns
    /// Variable representing self^exponent
    ///
    /// # Errors
    /// Returns error if computation fails
    pub fn powi(self, exponent: i32) -> AutodiffResult<Self> {
        self.powf(f64::from(exponent))
    }

    /// Square function (commonly used in probability distributions)
    ///
    /// # Returns
    /// Variable representing self^2
    ///
    /// # Errors
    /// Returns error if computation fails
    pub fn square(self) -> AutodiffResult<Self> {
        let cloned = self.clone();
        #[allow(clippy::arithmetic_side_effects)] // Intentional mathematical operation
        (self * cloned)
    }
}

// Arithmetic operator implementations
impl std::ops::Add for Variable {
    type Output = AutodiffResult<Self>;

    fn add(self, other: Self) -> Self::Output {
        self.binary_op(&other, BinaryOpType::Add)
    }
}

impl std::ops::Mul for Variable {
    type Output = AutodiffResult<Self>;

    fn mul(self, other: Self) -> Self::Output {
        self.binary_op(&other, BinaryOpType::Multiply)
    }
}

impl std::ops::Sub for Variable {
    type Output = AutodiffResult<Self>;

    fn sub(self, other: Self) -> Self::Output {
        self.binary_op(&other, BinaryOpType::Subtract)
    }
}

impl std::ops::Div for Variable {
    type Output = AutodiffResult<Self>;

    fn div(self, other: Self) -> Self::Output {
        self.binary_op(&other, BinaryOpType::Divide)
    }
}

// Scalar operations for convenience
impl std::ops::Add<f64> for Variable {
    type Output = AutodiffResult<Self>;

    fn add(self, scalar: f64) -> Self::Output {
        if !self.is_tracked {
            // Constant + constant = constant
            return Ok(Self::constant(self.value + scalar));
        }

        // Tracked variable + constant: record operation on same tape
        let mut tape_mut = self.tape.borrow_mut();
        let scalar_idx = tape_mut.create_constant_variable(scalar)?;
        let result_idx =
            tape_mut.record_binary_op(BinaryOpType::Add, self.tape_index, scalar_idx, self.value + scalar)?;
        drop(tape_mut);

        Ok(Self {
            value: self.value + scalar,
            tape_index: result_idx,
            tape: self.tape,
            is_tracked: true,
        })
    }
}

impl std::ops::Mul<f64> for Variable {
    type Output = AutodiffResult<Self>;

    fn mul(self, scalar: f64) -> Self::Output {
        if !self.is_tracked {
            // Constant * constant = constant
            return Ok(Self::constant(self.value * scalar));
        }

        // Tracked variable * constant: record operation on same tape
        let mut tape_mut = self.tape.borrow_mut();
        let scalar_idx = tape_mut.create_constant_variable(scalar)?;
        let result_idx =
            tape_mut.record_binary_op(BinaryOpType::Multiply, self.tape_index, scalar_idx, self.value * scalar)?;
        drop(tape_mut);

        Ok(Self {
            value: self.value * scalar,
            tape_index: result_idx,
            tape: self.tape,
            is_tracked: true,
        })
    }
}

impl std::ops::Sub<f64> for Variable {
    type Output = AutodiffResult<Self>;

    fn sub(self, scalar: f64) -> Self::Output {
        if !self.is_tracked {
            // Constant - constant = constant
            return Ok(Self::constant(self.value - scalar));
        }

        // Tracked variable - constant: record operation on same tape
        let mut tape_mut = self.tape.borrow_mut();
        let scalar_idx = tape_mut.create_constant_variable(scalar)?;
        let result_idx =
            tape_mut.record_binary_op(BinaryOpType::Subtract, self.tape_index, scalar_idx, self.value - scalar)?;
        drop(tape_mut);

        Ok(Self {
            value: self.value - scalar,
            tape_index: result_idx,
            tape: self.tape,
            is_tracked: true,
        })
    }
}

impl std::ops::Div<f64> for Variable {
    type Output = AutodiffResult<Self>;

    fn div(self, scalar: f64) -> Self::Output {
        if scalar.abs() < f64::EPSILON {
            return Err(AutodiffError::DivisionByZero);
        }

        if !self.is_tracked {
            // Constant / constant = constant
            return Ok(Self::constant(self.value / scalar));
        }

        // Tracked variable / constant: record operation on same tape
        let mut tape_mut = self.tape.borrow_mut();
        let scalar_idx = tape_mut.create_constant_variable(scalar)?;
        let result_idx =
            tape_mut.record_binary_op(BinaryOpType::Divide, self.tape_index, scalar_idx, self.value / scalar)?;
        drop(tape_mut);

        Ok(Self {
            value: self.value / scalar,
            tape_index: result_idx,
            tape: self.tape,
            is_tracked: true,
        })
    }
}

// Scalar operations with Variable on right side
impl std::ops::Add<Variable> for f64 {
    type Output = AutodiffResult<Variable>;

    fn add(self, var: Variable) -> Self::Output {
        var.add(self) // Addition is commutative
    }
}

impl std::ops::Mul<Variable> for f64 {
    type Output = AutodiffResult<Variable>;

    fn mul(self, var: Variable) -> Self::Output {
        var.mul(self) // Multiplication is commutative
    }
}

impl std::ops::Sub<Variable> for f64 {
    type Output = AutodiffResult<Variable>;

    fn sub(self, var: Variable) -> Self::Output {
        if !var.is_tracked {
            // Constant - constant = constant
            return Ok(Variable::constant(self - var.value));
        }

        // Constant - tracked variable: record operation on same tape
        let tape = var.tape;
        let mut tape_mut = tape.borrow_mut();
        let scalar_idx = tape_mut.create_constant_variable(self)?;
        let result_idx =
            tape_mut.record_binary_op(BinaryOpType::Subtract, scalar_idx, var.tape_index, self - var.value)?;
        drop(tape_mut);

        Ok(Variable {
            value: self - var.value,
            tape_index: result_idx,
            tape,
            is_tracked: true,
        })
    }
}

impl std::ops::Div<Variable> for f64 {
    type Output = AutodiffResult<Variable>;

    fn div(self, var: Variable) -> Self::Output {
        if var.value.abs() < Self::EPSILON {
            return Err(AutodiffError::DivisionByZero);
        }

        if !var.is_tracked {
            // Constant / constant = constant
            return Ok(Variable::constant(self / var.value));
        }

        // Constant / tracked variable: record operation on same tape
        let tape = var.tape;
        let mut tape_mut = tape.borrow_mut();
        let scalar_idx = tape_mut.create_constant_variable(self)?;
        let result_idx =
            tape_mut.record_binary_op(BinaryOpType::Divide, scalar_idx, var.tape_index, self / var.value)?;
        drop(tape_mut);

        Ok(Variable {
            value: self / var.value,
            tape_index: result_idx,
            tape,
            is_tracked: true,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::clone_on_ref_ptr)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_variable_creation() {
        let tape = Rc::new(RefCell::new(ComputationTape::new()));
        let var = Variable::new(5.0, tape).unwrap();
        assert_relative_eq!(var.value(), 5.0);
        assert!(var.is_tracked());
    }

    #[test]
    fn test_constant_creation() {
        let var = Variable::constant(3.0);
        assert_relative_eq!(var.value(), 3.0);
        assert!(!var.is_tracked());
    }

    #[test]
    fn test_basic_arithmetic() {
        let tape = Rc::new(RefCell::new(ComputationTape::new()));
        let x = Variable::new(2.0, tape.clone()).unwrap();
        let y = Variable::new(3.0, tape).unwrap();

        let sum = (x.clone() + y.clone()).unwrap();
        assert_relative_eq!(sum.value(), 5.0);

        let product = (x.clone() * y.clone()).unwrap();
        assert_relative_eq!(product.value(), 6.0);

        let difference = (x.clone() - y.clone()).unwrap();
        assert_relative_eq!(difference.value(), -1.0);

        let quotient = (x / y).unwrap();
        assert_relative_eq!(quotient.value(), 2.0 / 3.0);
    }

    #[test]
    fn test_scalar_operations() {
        let tape = Rc::new(RefCell::new(ComputationTape::new()));
        let x = Variable::new(4.0, tape).unwrap();

        let add_scalar = (x.clone() + 2.0).unwrap();
        assert_relative_eq!(add_scalar.value(), 6.0);

        let mul_scalar = (x.clone() * 3.0).unwrap();
        assert_relative_eq!(mul_scalar.value(), 12.0);

        let scalar_add = (5.0 + x.clone()).unwrap();
        assert_relative_eq!(scalar_add.value(), 9.0);

        let scalar_mul = (2.0 * x).unwrap();
        assert_relative_eq!(scalar_mul.value(), 8.0);
    }

    #[test]
    fn test_mathematical_functions() {
        let tape = Rc::new(RefCell::new(ComputationTape::new()));
        let x = Variable::new(1.0, tape).unwrap();

        let exp_x = x.clone().exp().unwrap();
        assert_relative_eq!(exp_x.value(), 1.0_f64.exp());

        let ln_x = x.clone().ln().unwrap();
        assert_relative_eq!(ln_x.value(), 0.0);

        let sqrt_x = x.clone().sqrt().unwrap();
        assert_relative_eq!(sqrt_x.value(), 1.0);

        let sin_x = x.clone().sin().unwrap();
        assert_relative_eq!(sin_x.value(), 1.0_f64.sin());

        let cos_x = x.clone().cos().unwrap();
        assert_relative_eq!(cos_x.value(), 1.0_f64.cos());

        let pow_x = x.powi(3).unwrap();
        assert_relative_eq!(pow_x.value(), 1.0);
    }

    #[test]
    fn test_square_function() {
        let tape = Rc::new(RefCell::new(ComputationTape::new()));
        let x = Variable::new(3.0, tape).unwrap();

        let x_squared = x.square().unwrap();
        assert_relative_eq!(x_squared.value(), 9.0);
    }

    #[test]
    fn test_error_handling() {
        let tape = Rc::new(RefCell::new(ComputationTape::new()));
        let x = Variable::new(-1.0, tape.clone()).unwrap();
        let zero = Variable::new(0.0, tape.clone()).unwrap();
        let y = Variable::new(5.0, tape).unwrap();

        // Test logarithm of negative number
        assert!(x.clone().ln().is_err());

        // Test square root of negative number
        assert!(x.sqrt().is_err());

        // Test division by zero
        assert!((y / zero).is_err());
    }

    #[test]
    fn test_mixed_constant_variable_operations() {
        let tape = Rc::new(RefCell::new(ComputationTape::new()));
        let var = Variable::new(4.0, tape).unwrap();
        let constant = Variable::constant(2.0);

        let result = (var + constant).unwrap();
        assert_relative_eq!(result.value(), 6.0);
        assert!(result.is_tracked()); // Result should be tracked if any operand is tracked
    }
}
