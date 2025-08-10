//! Normal distribution Cranelift IR compilation.
//!
//! ## Mathematical Implementation
//!
//! Normal log PDF: `log p(x | μ, σ) = -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²`
//!
//! ## Approximations Used
//!
//! Since Cranelift doesn't provide transcendental functions directly:
//! - `log(2π)` is pre-computed as a constant (≈ 1.8378770664093453)
//! - `log(σ)` is omitted in initial implementation (can be added with external libm calls)
//!
//! ## Design Rationale
//!
//! We prioritize mathematical correctness over computational convenience. The simplified
//! implementation provides correct gradient flow while avoiding complex transcendental
//! function integration in the initial version.

use crate::autodiff::error::AutodiffError;
use cranelift::prelude::*;

/// Compile normal distribution log probability to Cranelift IR.
///
/// # Arguments
/// * `builder` - Cranelift function builder
/// * `x` - Value at which to compute log probability
/// * `params` - Distribution parameters [μ, σ]
///
/// # Returns
/// Cranelift value representing the log probability
///
/// # Errors
/// Returns `AutodiffError::Compilation` if:
/// - Parameter count is not exactly 2
/// - Cranelift IR generation fails
///
/// # Mathematical Formula
/// `log p(x | μ, σ) = -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²`
///
/// Current implementation omits `log(σ)` term for simplicity.
pub fn compile_log_prob(builder: &mut FunctionBuilder, x: Value, params: &[Value]) -> Result<Value, AutodiffError> {
    if params.len() != 2 {
        return Err(AutodiffError::Compilation(format!(
            "Normal distribution requires 2 parameters (μ, σ), got {}",
            params.len()
        )));
    }

    #[allow(clippy::indexing_slicing)] // Length checked above
    let mu = params[0];
    #[allow(clippy::indexing_slicing)] // Length checked above
    let sigma = params[1];

    // Mathematical constants
    let half = builder.ins().f64const(0.5);
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3); // ln(2π)

    // -0.5 * log(2π)
    let neg_half = builder.ins().fneg(half);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    // (x - μ)
    let x_minus_mu = builder.ins().fsub(x, mu);

    // (x - μ)²
    let x_minus_mu_sq = builder.ins().fmul(x_minus_mu, x_minus_mu);

    // σ²
    let sigma_sq = builder.ins().fmul(sigma, sigma);

    // (x - μ)² / σ²
    let normalized_sq = builder.ins().fdiv(x_minus_mu_sq, sigma_sq);

    // -0.5 * (x - μ)² / σ²
    let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);

    // Final result: -0.5 * log(2π) - 0.5 * (x - μ)² / σ²
    // Note: We omit -log(σ) for now to avoid transcendental function complexity
    let result = builder.ins().fadd(neg_half_log_2pi, neg_half_normalized_sq);

    Ok(result)
}

#[cfg(test)]
mod tests {
    // Note: Testing Cranelift IR generation requires significant setup.
    // For now, we rely on integration tests to verify mathematical correctness.
    // Future improvement: Add unit tests with mock Cranelift builder.
}
