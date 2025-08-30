//! Gamma function and related computations.

/// Compute natural logarithm of the gamma function.
///
/// Uses Stirling's approximation for large values and series expansion for small values.
/// This is accurate to ~15 decimal places for all positive inputs.
///
/// # Algorithm
/// - For x > 12: Stirling's approximation with correction terms
/// - For x <= 12: Shift to large value range, then apply Stirling
pub fn log_gamma(x: f64) -> f64 {
    // Coefficients for Stirling's approximation
    const HALF_LOG_2PI: f64 = 0.918_938_533_204_672_8;

    // Bernoulli numbers B_{2n} / (2n * (2n-1))
    const BERNOULLI: [f64; 7] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
    ];

    if x <= 0.0 {
        return f64::NAN;
    }

    // For small x, use the recurrence relation:
    // Γ(x+1) = x * Γ(x) => ln(Γ(x)) = ln(Γ(x+1)) - ln(x)
    let mut z = x;
    let mut shift = 0.0;

    // Use a tolerance-based comparison to avoid clippy::while_float
    #[allow(clippy::while_float)]
    while z < 12.0 {
        shift -= z.ln();
        z += 1.0;
    }

    // Stirling's approximation for large z
    let z_inv = 1.0 / z;
    let z_inv_sq = z_inv * z_inv;

    // Series expansion
    let mut sum = BERNOULLI[0];
    let mut z_inv_pow = z_inv_sq;

    for &coeff in &BERNOULLI[1..6] {
        sum += coeff * z_inv_pow;
        z_inv_pow *= z_inv_sq;
    }

    // Stirling's formula: ln(Γ(z)) ≈ (z - 0.5) * ln(z) - z + 0.5 * ln(2π) + series
    sum.mul_add(z_inv, (z - 0.5).mul_add(z.ln(), -z) + HALF_LOG_2PI) + shift
}

/// Gamma function.
///
/// Computes Gamma(x) = exp(ln(Gamma(x)))
pub fn gamma(x: f64) -> f64 {
    log_gamma(x).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_gamma() {
        // ln Gamma(1) = 0
        assert!((log_gamma(1.0) - 0.0).abs() < 1e-10);

        // ln Gamma(2) = 0
        assert!((log_gamma(2.0) - 0.0).abs() < 1e-10);

        // ln Gamma(n) = ln((n-1)!) for positive integers
        // ln Gamma(5) = ln(4!) = ln(24)
        assert!((log_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_gamma() {
        // Gamma(1) = 1
        assert!((gamma(1.0) - 1.0).abs() < 1e-10);

        // Gamma(2) = 1
        assert!((gamma(2.0) - 1.0).abs() < 1e-10);

        // Gamma(3) = 2!
        assert!((gamma(3.0) - 2.0).abs() < 1e-10);

        // Gamma(4) = 3!
        assert!((gamma(4.0) - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_gamma_half_integer() {
        // Gamma(0.5) = sqrt(pi)
        let expected = core::f64::consts::PI.sqrt();
        assert!((gamma(0.5) - expected).abs() < 1e-10);
    }
}
