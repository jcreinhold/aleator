//! Gamma distribution Cranelift IR compilation.
//!
//! ## Mathematical Implementation
//!
//! Gamma log PDF: `log p(x | α, β) = (α-1) * log(x) - β*x - log(Γ(α)) + α*log(β)`
//!
//! Where:
//! - α (alpha) is the shape parameter
//! - β (beta) is the rate parameter
//!
//! ## Design Rationale
//!
//! The Gamma distribution requires log-gamma function evaluation, which we approximate
//! using Stirling's formula. This provides reasonable accuracy for typical parameter
//! values while avoiding complex mathematical library dependencies.

use super::math_utils;
use crate::autodiff::error::AutodiffError;
use cranelift::prelude::*;

/// Compile gamma distribution log probability to Cranelift IR.
///
/// # Arguments
/// * `builder` - Cranelift function builder
/// * `x` - Value at which to compute log probability
/// * `params` - Distribution parameters [α, β] (shape, rate)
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
/// `log p(x | α, β) = (α-1) * log(x) - β*x - log(Γ(α)) + α*log(β)`
pub fn compile_log_prob(builder: &mut FunctionBuilder, x: Value, params: &[Value]) -> Result<Value, AutodiffError> {
    if params.len() != 2 {
        return Err(AutodiffError::Compilation(format!(
            "Gamma distribution requires 2 parameters (α, β), got {}",
            params.len()
        )));
    }

    #[allow(clippy::indexing_slicing)] // Length checked above
    let alpha = params[0]; // Shape parameter
    #[allow(clippy::indexing_slicing)] // Length checked above
    let beta = params[1]; // Rate parameter

    // Constants
    let one = builder.ins().f64const(1.0);

    // (α - 1)
    let alpha_minus_1 = builder.ins().fsub(alpha, one);

    // log(x)
    let log_x = math_utils::log(builder, x)?;

    // (α - 1) * log(x)
    let term1 = builder.ins().fmul(alpha_minus_1, log_x);

    // β * x
    let beta_x = builder.ins().fmul(beta, x);

    // log(Γ(α))
    let log_gamma_alpha = math_utils::log_gamma(builder, alpha)?;

    // log(β)
    let log_beta = math_utils::log(builder, beta)?;

    // α * log(β)
    let alpha_log_beta = builder.ins().fmul(alpha, log_beta);

    // Assemble: (α-1)*log(x) - β*x - log(Γ(α)) + α*log(β)
    let result = builder.ins().fsub(term1, beta_x);
    let result = builder.ins().fsub(result, log_gamma_alpha);
    let result = builder.ins().fadd(result, alpha_log_beta);

    Ok(result)
}

#[cfg(test)]
mod tests {
    // Note: Testing Cranelift IR generation requires significant setup.
    // For now, we rely on integration tests to verify mathematical correctness.
    // The approximations used here should be compared against the exact
    // implementations in aleator_core::math::special_functions.
}
