//! Beta distribution Cranelift IR compilation.
//!
//! ## Mathematical Implementation
//!
//! Beta log PDF: `log p(x | α, β) = (α-1) * log(x) + (β-1) * log(1-x) - log(B(α, β))`
//!
//! Where:
//! - α (alpha) is the first shape parameter
//! - β (beta) is the second shape parameter  
//! - B(α, β) is the beta function
//!
//! ## Design Rationale
//!
//! The Beta distribution requires log-beta function evaluation, which we implement
//! using the relationship B(α, β) = Γ(α)Γ(β) / Γ(α+β) and our log-gamma approximations.

use super::math_utils;
use crate::autodiff::error::AutodiffError;
use cranelift::prelude::*;

/// Compile beta distribution log probability to Cranelift IR.
///
/// # Arguments
/// * `builder` - Cranelift function builder
/// * `x` - Value at which to compute log probability (should be in [0,1])
/// * `params` - Distribution parameters [α, β] (shape1, shape2)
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
/// `log p(x | α, β) = (α-1) * log(x) + (β-1) * log(1-x) - log(B(α, β))`
pub fn compile_log_prob(builder: &mut FunctionBuilder, x: Value, params: &[Value]) -> Result<Value, AutodiffError> {
    if params.len() != 2 {
        return Err(AutodiffError::Compilation(format!(
            "Beta distribution requires 2 parameters (α, β), got {}",
            params.len()
        )));
    }

    #[allow(clippy::indexing_slicing)] // Length checked above
    let alpha = params[0]; // First shape parameter
    #[allow(clippy::indexing_slicing)] // Length checked above
    let beta_param = params[1]; // Second shape parameter

    // Constants
    let one = builder.ins().f64const(1.0);

    // (α - 1)
    let alpha_minus_1 = builder.ins().fsub(alpha, one);

    // (β - 1)
    let beta_minus_1 = builder.ins().fsub(beta_param, one);

    // log(x)
    let log_x = math_utils::log(builder, x)?;

    // (1 - x)
    let one_minus_x = builder.ins().fsub(one, x);

    // log(1 - x)
    let log_one_minus_x = math_utils::log(builder, one_minus_x)?;

    // (α - 1) * log(x)
    let term1 = builder.ins().fmul(alpha_minus_1, log_x);

    // (β - 1) * log(1 - x)
    let term2 = builder.ins().fmul(beta_minus_1, log_one_minus_x);

    // log(B(α, β)) using log(Γ(α)) + log(Γ(β)) - log(Γ(α+β))
    let log_beta_func = math_utils::log_beta(builder, alpha, beta_param)?;

    // Assemble: (α-1)*log(x) + (β-1)*log(1-x) - log(B(α,β))
    let result = builder.ins().fadd(term1, term2);
    let result = builder.ins().fsub(result, log_beta_func);

    Ok(result)
}

#[cfg(test)]
mod tests {
    // Note: Testing Cranelift IR generation requires significant setup.
    // For now, we rely on integration tests to verify mathematical correctness.
    // The approximations used here should be compared against the exact
    // implementations in aleator_core::math::special_functions.
}
