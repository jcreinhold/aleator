//! Value wrapper for automatic differentiation.
//!
//! This module implements the core `Value` type that enables natural Rust expressions
//! to automatically build computation graphs during recording mode while maintaining
//! zero overhead in execution mode.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Value has ONE concern - building graphs during recording
//! - **Not Complected**: Recording logic stays separate from execution logic
//! - **Deep Module**: Simple interface hides graph construction complexity
//!
//! # Usage
//!
//! ```rust,no_run
//! use aleator::autodiff::api::values::Value;
//! use aleator::autodiff::compiler::graphs::graph::NodeId;
//!
//! // In execution mode - zero overhead
//! let x = Value::Immediate(3.14);
//! let y = x.sin(None).cos(None); // Compiles to raw f64 operations
//!
//! // In recording mode - builds graph nodes
//! let param_node = NodeId(0); // Example node ID
//! let x = Value::Node(param_node);
//! let y = x.sin(None).cos(None); // Creates Sin and Cos graph nodes
//! ```

use super::super::compiler::graphs::graph::GraphBuilder;
use super::super::compiler::graphs::nodes::NodeId;
use super::super::compiler::graphs::nodes::OpType;
use std::cell::RefCell;
use std::marker::PhantomData;

// Mathematical operation modules
pub mod elementary;
pub mod pooled;
pub mod selection;
pub mod trigonometric;

// Thread-local storage for the current GraphBuilder
thread_local! {
    static CURRENT_BUILDER: RefCell<Option<*mut GraphBuilder>> = const { RefCell::new(None) };
}

/// Context manager for setting the thread-local `GraphBuilder`.
///
/// This enables Value operations to access the builder implicitly,
/// maintaining ergonomic operator syntax while properly handling mixed values.
pub struct GraphBuilderContext<'a> {
    prev: Option<*mut GraphBuilder>,
    _phantom: PhantomData<&'a mut GraphBuilder>,
}

impl Drop for GraphBuilderContext<'_> {
    fn drop(&mut self) {
        // Restore the previous builder when the context exits
        CURRENT_BUILDER.with(|b| {
            *b.borrow_mut() = self.prev;
        });
    }
}

/// A value that can be either an immediate f64 (execution mode) or a graph node (recording mode).
///
/// This type enables natural Rust mathematical expressions to work seamlessly with
/// automatic differentiation by building computation graphs during recording mode.
#[derive(Debug, Clone)]
pub enum Value {
    /// Execution mode: direct f64 value with zero overhead
    Immediate(f64),
    /// Recording mode: reference to a node in the computation graph
    Node(NodeId),
}

impl Value {
    /// Create a new immediate value (execution mode).
    pub fn immediate(value: f64) -> Self {
        Self::Immediate(value)
    }

    /// Create a new node value (recording mode).
    pub fn node(id: NodeId) -> Self {
        Self::Node(id)
    }

    /// Get the value as f64 for `SampleValue` trait.
    /// In recording mode, this panics as we can't get concrete values.
    /// Extract the immediate value.
    ///
    /// # Panics
    /// Panics if called on a node value (recording mode). This is intentional as it indicates
    /// a programming error where gradient computation and value extraction are mixed.
    pub fn as_f64(&self) -> f64 {
        match self {
            Self::Immediate(val) => *val,
            Self::Node(_) => panic!(
                "Cannot convert graph node to f64 during recording mode - use into_immediate() or check is_immediate() first"
            ),
        }
    }

    /// Set a `GraphBuilder` for the duration of the callback.
    ///
    /// This enables natural syntax for composite expressions by making the builder
    /// available through thread-local storage.
    pub fn with_builder<F, R>(builder: &mut GraphBuilder, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        // Save the current builder (if any)
        let prev = CURRENT_BUILDER.with(|b| {
            let prev = *b.borrow();
            *b.borrow_mut() = Some(std::ptr::from_mut(builder));
            prev
        });

        // Create a context that will restore the previous builder on drop
        let _ctx = GraphBuilderContext {
            prev,
            _phantom: PhantomData,
        };

        // Execute the callback
        f()
    }

    /// Get the thread-local builder if available.
    fn get_thread_local_builder() -> Option<*mut GraphBuilder> {
        CURRENT_BUILDER.with(|b| *b.borrow())
    }

    /// Extract the immediate value if in execution mode.
    ///
    /// # Panics
    /// Panics if called on a node value (recording mode). This is intentional as it indicates
    /// a programming error where gradient computation and value extraction are mixed.
    pub fn into_immediate(self) -> f64 {
        match self {
            Self::Immediate(val) => val,
            Self::Node(_) => panic!("Cannot extract immediate value from node value - check is_immediate() first"),
        }
    }

    /// Extract the node ID if in recording mode.
    ///
    /// # Panics
    /// Panics if called on an immediate value (execution mode). This is intentional as it indicates
    /// a programming error where the value is not in the expected recording mode.
    pub fn into_node(self) -> NodeId {
        match self {
            Self::Immediate(_) => panic!("Cannot extract node from immediate value - check is_node() first"),
            Self::Node(id) => id,
        }
    }

    /// Check if this value is in execution mode.
    pub fn is_immediate(&self) -> bool {
        matches!(self, Self::Immediate(_))
    }

    /// Check if this value is in recording mode.
    pub fn is_node(&self) -> bool {
        matches!(self, Self::Node(_))
    }

    /// Fused multiply-add: self * a + b
    ///
    /// This is the operation that clippy automatically optimizes expressions to.
    /// Provides better accuracy and performance than separate multiply and add operations.
    pub fn mul_add(self, a: Self, b: Self, builder: Option<&mut GraphBuilder>) -> Self {
        self.ternary_op(a, b, &OpType::MulAdd, builder)
    }

    /// Absolute value: |self|
    pub fn abs(self, builder: Option<&mut GraphBuilder>) -> Self {
        self.unary_op(&OpType::Abs, builder)
    }

    /// Apply a unary operation to this value.
    ///
    /// In execution mode, this applies the operation directly to the f64 value.
    /// In recording mode, this creates a new graph node with the operation.
    pub(crate) fn unary_op(self, op: &OpType, mut builder: Option<&mut GraphBuilder>) -> Self {
        match self {
            Self::Immediate(val) => {
                // Execute operation directly on f64 value
                let result = apply_unary_immediate(op, val);
                Self::Immediate(result)
            }
            Self::Node(input_node) => {
                // Try to get builder from thread-local if not provided
                let builder_ptr = if builder.is_none() {
                    Self::get_thread_local_builder()
                } else {
                    None
                };

                let builder = if let Some(ref mut b) = builder {
                    b
                } else if let Some(ptr) = builder_ptr {
                    // SAFETY: The pointer comes from thread-local storage and is valid for the scope
                    unsafe { &mut *ptr }
                } else {
                    // This panic is intentional - recording mode requires a builder
                    panic!(
                        "GraphBuilder required for recording mode - use Value::with_builder() or provide builder explicitly"
                    )
                };

                let result_node = builder.operation(op, &[input_node]);
                Self::Node(result_node)
            }
        }
    }

    /// Apply a binary operation to two values.
    ///
    /// Handles mixed operations (Value + f64, f64 + Value) by converting to Value first.
    pub(crate) fn binary_op(self, other: Self, op: &OpType, mut builder: Option<&mut GraphBuilder>) -> Self {
        match (self, other) {
            (Self::Immediate(a), Self::Immediate(b)) => {
                // Execute operation directly on f64 values
                let result = apply_binary_immediate(op, a, b);
                Self::Immediate(result)
            }
            (Self::Node(a), Self::Node(b)) => {
                // Try to get builder from thread-local if not provided
                let builder_ptr = if builder.is_none() {
                    Self::get_thread_local_builder()
                } else {
                    None
                };

                let builder = if let Some(ref mut b) = builder {
                    b
                } else if let Some(ptr) = builder_ptr {
                    // SAFETY: The pointer comes from thread-local storage and is valid for the scope
                    unsafe { &mut *ptr }
                } else {
                    // This panic is intentional - recording mode requires a builder
                    panic!(
                        "GraphBuilder required for recording mode - use Value::with_builder() or provide builder explicitly"
                    )
                };

                let result_node = builder.operation(op, &[a, b]);
                Self::Node(result_node)
            }
            (Self::Immediate(val), Self::Node(node)) => {
                // Try to get builder from thread-local if not provided
                let builder_ptr = if builder.is_none() {
                    Self::get_thread_local_builder()
                } else {
                    None
                };

                let builder = if let Some(ref mut b) = builder {
                    b
                } else if let Some(ptr) = builder_ptr {
                    // SAFETY: The pointer comes from thread-local storage and is valid for the scope
                    unsafe { &mut *ptr }
                } else {
                    panic!("GraphBuilder required for mixed operations")
                };

                let const_node = builder.constant(val);
                let result_node = builder.operation(op, &[const_node, node]);
                Self::Node(result_node)
            }
            (Self::Node(node), Self::Immediate(val)) => {
                // Try to get builder from thread-local if not provided
                let builder_ptr = if builder.is_none() {
                    Self::get_thread_local_builder()
                } else {
                    None
                };

                let builder = if let Some(ref mut b) = builder {
                    b
                } else if let Some(ptr) = builder_ptr {
                    // SAFETY: The pointer comes from thread-local storage and is valid for the scope
                    unsafe { &mut *ptr }
                } else {
                    panic!("GraphBuilder required for mixed operations")
                };

                let const_node = builder.constant(val);
                let result_node = builder.operation(op, &[node, const_node]);
                Self::Node(result_node)
            }
        }
    }

    /// Apply a ternary operation to three values.
    pub(crate) fn ternary_op(
        self,
        second: Self,
        third: Self,
        op: &OpType,
        mut builder: Option<&mut GraphBuilder>,
    ) -> Self {
        match (self, second, third) {
            (Self::Immediate(a), Self::Immediate(b), Self::Immediate(c)) => {
                // Execute operation directly on f64 values
                let result = apply_ternary_immediate(op, a, b, c);
                Self::Immediate(result)
            }
            (Self::Node(a), Self::Node(b), Self::Node(c)) => {
                // Try to get builder from thread-local if not provided
                let builder_ptr = if builder.is_none() {
                    Self::get_thread_local_builder()
                } else {
                    None
                };

                let builder = if let Some(ref mut b) = builder {
                    b
                } else if let Some(ptr) = builder_ptr {
                    // SAFETY: The pointer comes from thread-local storage and is valid for the scope
                    unsafe { &mut *ptr }
                } else {
                    // This panic is intentional - recording mode requires a builder
                    panic!(
                        "GraphBuilder required for recording mode - use Value::with_builder() or provide builder explicitly"
                    )
                };

                let result_node = builder.operation(op, &[a, b, c]);
                Self::Node(result_node)
            }
            _ => panic!("Cannot mix immediate and node values in ternary operations"),
        }
    }
}

/// Apply a unary operation to an immediate f64 value.
fn apply_unary_immediate(op: &OpType, val: f64) -> f64 {
    match op {
        OpType::Neg => -val,
        OpType::Exp => val.exp(),
        OpType::Exp2 => val.exp2(),
        OpType::ExpM1 => val.exp_m1(),
        OpType::Log => val.ln(),
        OpType::Log2 => val.log2(),
        OpType::Log10 => val.log10(),
        OpType::Ln1p => val.ln_1p(),
        OpType::Sqrt => val.sqrt(),
        OpType::Cbrt => val.cbrt(),
        OpType::Inv => 1.0 / val,
        OpType::Signum => val.signum(),
        OpType::Sin => val.sin(),
        OpType::Cos => val.cos(),
        OpType::LogGamma => aleator_core::math::log_gamma(val),
        OpType::Abs => val.abs(),
        _ => panic!("Unsupported unary operation: {op:?}"),
    }
}

/// Apply a binary operation to immediate f64 values.
fn apply_binary_immediate(op: &OpType, a: f64, b: f64) -> f64 {
    match op {
        OpType::Add => a + b,
        OpType::Sub => a - b,
        OpType::Mul => a * b,
        OpType::Div => a / b,
        OpType::Pow => a.powf(b),
        OpType::Max => a.max(b),
        OpType::Min => a.min(b),
        _ => panic!("Unsupported binary operation: {op:?}"),
    }
}

/// Apply a ternary operation to immediate f64 values.
fn apply_ternary_immediate(op: &OpType, a: f64, b: f64, c: f64) -> f64 {
    match op {
        OpType::MulAdd => a.mul_add(b, c), // a * b + c
        _ => panic!("Unsupported ternary operation: {op:?}"),
    }
}

// Conversion from f64 for mixed operations
impl From<f64> for Value {
    fn from(val: f64) -> Self {
        Self::Immediate(val)
    }
}

// Basic arithmetic operator overloading (will be extended in arithmetic.rs)
impl std::ops::Add for Value {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.binary_op(other, &OpType::Add, None)
    }
}

impl std::ops::Sub for Value {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.binary_op(other, &OpType::Sub, None)
    }
}

impl std::ops::Mul for Value {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.binary_op(other, &OpType::Mul, None)
    }
}

impl std::ops::Div for Value {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        self.binary_op(other, &OpType::Div, None)
    }
}

impl std::ops::Neg for Value {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary_op(&OpType::Neg, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_immediate_arithmetic() {
        let a = Value::immediate(3.0);
        let b = Value::immediate(4.0);

        let sum = a.clone() + b.clone();
        assert_eq!(sum.into_immediate(), 7.0);

        let product = a.clone() * b;
        assert_eq!(product.into_immediate(), 12.0);

        let neg = -a;
        assert_eq!(neg.into_immediate(), -3.0);
    }

    #[test]
    fn test_immediate_math_functions() {
        let x = Value::immediate(2.0);

        let exp_x = x.clone().unary_op(&OpType::Exp, None);
        assert!((exp_x.into_immediate() - 2.0_f64.exp()).abs() < 1e-10);

        let sqrt_x = x.unary_op(&OpType::Sqrt, None);
        assert!((sqrt_x.into_immediate() - 2.0_f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn test_value_type_checks() {
        let immediate = Value::immediate(42.0);
        let node = Value::node(NodeId(0));

        assert!(immediate.is_immediate());
        assert!(!immediate.is_node());

        assert!(!node.is_immediate());
        assert!(node.is_node());
    }

    #[test]
    fn test_from_f64_conversion() {
        let val: Value = 3.1.into();
        assert!(val.is_immediate());
        assert_eq!(val.into_immediate(), 3.1);
    }

    #[test]
    fn test_mul_add_immediate() {
        let x = Value::immediate(2.0);
        let a = Value::immediate(3.0);
        let b = Value::immediate(4.0);

        let result = x.mul_add(a, b, None);
        assert_eq!(result.into_immediate(), 10.0); // 2 * 3 + 4 = 10
    }

    #[test]
    fn test_abs_immediate() {
        let pos = Value::immediate(5.0);
        let neg = Value::immediate(-3.0);

        let abs_pos = pos.abs(None);
        let abs_neg = neg.abs(None);

        assert_eq!(abs_pos.into_immediate(), 5.0);
        assert_eq!(abs_neg.into_immediate(), 3.0);
    }
}
