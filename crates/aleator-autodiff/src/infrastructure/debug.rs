//! Debug utilities for automatic differentiation.
//!
//! This module provides debug-only utilities for tracking errors and
//! debugging issues in compiled gradient functions. These are only
//! active in debug builds to maintain zero overhead in release mode.

use std::fmt;

/// Mathematical error types that can occur during gradient computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathErrorKind {
    /// Attempted to compute log of non-positive value.
    LogOfNonPositive,
    /// Division by zero.
    DivisionByZero,
    /// Square root of negative value.
    SqrtOfNegative,
    /// Invalid Beta distribution parameters.
    InvalidBetaParams,
    /// Invalid Gamma distribution parameters.
    InvalidGammaParams,
}

/// Context for tracking errors during gradient computation.
///
/// This is only active in debug builds to maintain zero overhead in release.
#[derive(Debug, Clone)]
pub struct ErrorContext {
    /// Errors encountered during execution
    pub errors: Vec<ErrorRecord>,
    /// Current operation being executed
    pub current_operation: Option<String>,
    /// Current parameters
    pub parameters: Vec<f64>,
}

/// Record of a mathematical error with context.
#[derive(Debug, Clone)]
pub struct ErrorRecord {
    /// Type of error
    pub kind: MathErrorKind,
    /// Operation that failed
    pub operation: String,
    /// Input values that caused the error
    pub input_values: Vec<f64>,
    /// Instruction index in IR
    pub instruction_index: usize,
}

impl ErrorContext {
    /// Create new error context
    pub const fn new() -> Self {
        Self {
            errors: Vec::new(),
            current_operation: None,
            parameters: Vec::new(),
        }
    }

    /// Record an error with context
    pub fn record_error(&mut self, kind: MathErrorKind, inputs: Vec<f64>) {
        if let Some(ref op) = self.current_operation {
            self.errors.push(ErrorRecord {
                kind,
                operation: op.clone(),
                input_values: inputs,
                instruction_index: self.errors.len(),
            });
        }
    }

    /// Check if any errors occurred
    pub const fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    /// Generate user-friendly error message
    pub fn format_errors(&self) -> String {
        use std::fmt::Write;

        let mut msg = String::new();
        let _ = writeln!(
            msg,
            "\n╭─ Mathematical Error in Probabilistic Model ────────────────────────────────╮"
        );
        let _ = writeln!(
            msg,
            "│                                                                              │"
        );

        for error in &self.errors {
            let _ = write!(msg, "│  Error: ");

            match error.kind {
                MathErrorKind::LogOfNonPositive => {
                    let val = error.input_values.first().copied().unwrap_or(0.0);
                    let _ = writeln!(
                        msg,
                        "Attempted log({val:.4})                                          │"
                    );
                    let _ = writeln!(
                        msg,
                        "│         Log requires positive values                                        │"
                    );
                }
                MathErrorKind::DivisionByZero => {
                    let _ = writeln!(msg, "Division by zero                                              │");
                    let _ = writeln!(
                        msg,
                        "│         Check distribution parameters                                       │"
                    );
                }
                MathErrorKind::SqrtOfNegative => {
                    let val = error.input_values.first().copied().unwrap_or(0.0);
                    let _ = writeln!(msg, "Square root of negative value ({val:.4})                        │");
                    let _ = writeln!(
                        msg,
                        "│         Ensure variance parameters are non-negative                         │"
                    );
                }
                MathErrorKind::InvalidBetaParams => {
                    let _ = writeln!(msg, "Invalid Beta distribution parameters                          │");
                    let _ = writeln!(
                        msg,
                        "│         Ensure alpha > 0 and beta > 0                                       │"
                    );
                }
                MathErrorKind::InvalidGammaParams => {
                    let _ = writeln!(msg, "Invalid Gamma distribution parameters                         │");
                    let _ = writeln!(
                        msg,
                        "│         Ensure shape > 0 and rate > 0                                       │"
                    );
                }
            }

            let _ = writeln!(
                msg,
                "│                                                                              │"
            );
            let _ = writeln!(
                msg,
                "│  Location: {}                                                    │",
                error.operation
            );
            let _ = writeln!(
                msg,
                "│  Instruction: #{}                                                           │",
                error.instruction_index
            );
            let _ = writeln!(
                msg,
                "│                                                                              │"
            );
        }

        let _ = writeln!(
            msg,
            "│  Parameters: {:?}                                                          │",
            &self.parameters
        );
        let _ = writeln!(
            msg,
            "╰──────────────────────────────────────────────────────────────────────────────╯"
        );

        msg
    }
}

impl Default for ErrorContext {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for ErrorContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.format_errors())
    }
}

#[cfg(debug_assertions)]
thread_local! {
    /// Thread-local storage for error context in debug mode
    static DEBUG_CONTEXT: std::cell::RefCell<Option<ErrorContext>> = const { std::cell::RefCell::new(None) };
}

/// Set up debug context for current thread
#[cfg(debug_assertions)]
pub fn setup_debug_context() {
    DEBUG_CONTEXT.with(|ctx| {
        *ctx.borrow_mut() = Some(ErrorContext::new());
    });
}

/// Clear debug context
#[cfg(debug_assertions)]
pub fn clear_debug_context() {
    DEBUG_CONTEXT.with(|ctx| {
        *ctx.borrow_mut() = None;
    });
}

/// Get debug context if available
#[cfg(debug_assertions)]
pub fn get_debug_context() -> Option<ErrorContext> {
    DEBUG_CONTEXT.with(|ctx| ctx.borrow().clone())
}

/// No-op versions for release builds
#[cfg(not(debug_assertions))]
#[allow(missing_docs)]
pub fn setup_debug_context() {}

#[cfg(not(debug_assertions))]
#[allow(missing_docs)]
pub fn clear_debug_context() {}

#[cfg(not(debug_assertions))]
#[allow(missing_docs)]
pub fn get_debug_context() -> Option<ErrorContext> {
    None
}

/// Record a math error in debug mode.
/// No-op in release builds for zero overhead.
#[cfg(debug_assertions)]
pub fn record_math_error(kind: MathErrorKind, operation: &str, inputs: Vec<f64>) {
    DEBUG_CONTEXT.with(|ctx| {
        if let Some(ref mut context) = *ctx.borrow_mut() {
            context.current_operation = Some(operation.to_string());
            context.record_error(kind, inputs);
        }
    });
}

/// No-op version for release builds
#[cfg(not(debug_assertions))]
#[inline(always)]
pub fn record_math_error(_kind: MathErrorKind, _operation: &str, _inputs: Vec<f64>) {}
