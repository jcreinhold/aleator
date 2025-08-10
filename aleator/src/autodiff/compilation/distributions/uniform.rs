//! Uniform distribution Cranelift IR compilation.
//!
//! ## Mathematical Implementation
//!
//! Uniform log PDF: `log p(x | a, b) = -log(b - a)` if `a ≤ x ≤ b`, else `-∞`
//!
//! ## Design Rationale
//!
//! The uniform distribution has a simple constant log probability within bounds
//! and negative infinity outside bounds. We implement bounds checking using
//! conditional logic with Cranelift's comparison and select instructions.

use crate::autodiff::error::AutodiffError;
use cranelift::prelude::*;

/// Compile uniform distribution log probability to Cranelift IR.
///
/// # Arguments
/// * `builder` - Cranelift function builder
/// * `x` - Value at which to compute log probability
/// * `params` - Distribution parameters [a, b] (lower bound, upper bound)
///
/// # Returns
/// Cranelift value representing the log probability
///
/// # Errors
/// Returns `AutodiffError::Compilation` if:
/// - Parameter count is not exactly 2
/// - Cranelift IR generation fails
/// - Mathematical function approximations fail
///
/// # Mathematical Formula
/// `log p(x | a, b) = -log(b - a)` if `a ≤ x ≤ b`, else `-∞`
pub fn compile_log_prob(builder: &mut FunctionBuilder, x: Value, params: &[Value]) -> Result<Value, AutodiffError> {
    if params.len() != 2 {
        return Err(AutodiffError::Compilation(format!(
            "Uniform distribution requires 2 parameters (a, b), got {}",
            params.len()
        )));
    }

    #[allow(clippy::indexing_slicing)] // Length checked above
    let a = params[0]; // Lower bound
    #[allow(clippy::indexing_slicing)] // Length checked above
    let b = params[1]; // Upper bound

    // Check bounds: a ≤ x ≤ b
    let x_ge_a = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, x, a);
    let x_le_b = builder.ins().fcmp(FloatCC::LessThanOrEqual, x, b);
    let in_bounds = builder.ins().band(x_ge_a, x_le_b);

    // Compute -log(b - a)
    let range = builder.ins().fsub(b, a);

    // Use our log function from math_utils
    use super::math_utils;
    let log_range = math_utils::log(builder, range)?;
    let neg_log_range = builder.ins().fneg(log_range);

    // Return -log(b-a) if in bounds, else -∞
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    let result = builder.ins().select(in_bounds, neg_log_range, neg_inf);

    Ok(result)
}

#[cfg(test)]
mod tests {
    // Note: Testing Cranelift IR generation requires significant setup.
    // For now, we rely on integration tests to verify mathematical correctness.
    // Future improvement: Add unit tests with mock Cranelift builder.
}
