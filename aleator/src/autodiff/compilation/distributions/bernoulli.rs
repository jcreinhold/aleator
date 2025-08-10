//! Bernoulli distribution Cranelift IR compilation.
//!
//! ## Mathematical Implementation
//!
//! Bernoulli log PMF: `log p(x | p) = x * log(p) + (1 - x) * log(1 - p)`
//!
//! ## Design Rationale
//!
//! The Bernoulli distribution is discrete but we implement it for continuous values
//! where x should be 0 or 1. We use the standard log probability formula without
//! bounds checking for simplicity in the initial implementation.

use crate::autodiff::error::AutodiffError;
use cranelift::prelude::*;

/// Compile Bernoulli distribution log probability to Cranelift IR.
///
/// # Arguments
/// * `builder` - Cranelift function builder
/// * `x` - Value at which to compute log probability (should be 0 or 1)
/// * `params` - Distribution parameters [p] (success probability)
///
/// # Returns
/// Cranelift value representing the log probability
///
/// # Errors
/// Returns `AutodiffError::Compilation` if:
/// - Parameter count is not exactly 1
/// - Cranelift IR generation fails
///
/// # Mathematical Formula
/// `log p(x | p) = x * log(p) + (1 - x) * log(1 - p)`
///
/// Note: This implementation uses approximations for log functions.
pub fn compile_log_prob(builder: &mut FunctionBuilder, x: Value, params: &[Value]) -> Result<Value, AutodiffError> {
    if params.len() != 1 {
        return Err(AutodiffError::Compilation(format!(
            "Bernoulli distribution requires 1 parameter (p), got {}",
            params.len()
        )));
    }

    #[allow(clippy::indexing_slicing)] // Length checked above
    let p = params[0]; // Success probability

    // Constants
    let one = builder.ins().f64const(1.0);

    // (1 - x)
    let one_minus_x = builder.ins().fsub(one, x);

    // (1 - p)
    let one_minus_p = builder.ins().fsub(one, p);

    // Use the math utilities for log functions
    use super::math_utils;
    let log_p = math_utils::log(builder, p)?;
    let log_one_minus_p = math_utils::log(builder, one_minus_p)?;

    // x * log(p)
    let x_log_p = builder.ins().fmul(x, log_p);

    // (1-x) * log(1-p)
    let one_minus_x_log_one_minus_p = builder.ins().fmul(one_minus_x, log_one_minus_p);

    // Final result: x * log(p) + (1-x) * log(1-p)
    let result = builder.ins().fadd(x_log_p, one_minus_x_log_one_minus_p);

    Ok(result)
}

#[cfg(test)]
mod tests {
    // Note: Testing Cranelift IR generation requires significant setup.
    // For now, we rely on integration tests to verify mathematical correctness.
    // The log approximations used here are very rough and mainly for demonstration.
    // A production implementation would use proper libm calls or better approximations.
}
