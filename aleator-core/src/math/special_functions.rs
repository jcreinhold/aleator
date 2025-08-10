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

/// Log beta function.
///
/// B(a, b) = Γ(a)Γ(b) / Γ(a+b)
/// ln B(a, b) = ln Γ(a) + ln Γ(b) - ln Γ(a+b)
pub fn log_beta(a: f64, b: f64) -> f64 {
    log_gamma(a) + log_gamma(b) - log_gamma(a + b)
}

/// More accurate digamma (ψ) function approximation using Stirling's series.
///
/// This provides much better accuracy than the crude approximation,
/// especially important for NUTS where gradient accuracy matters.
///
/// The digamma function is the logarithmic derivative of the gamma function:
/// ψ(x) = d/dx ln(Γ(x)) = Γ'(x) / Γ(x)
pub fn digamma(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0; // Invalid domain, return 0 to avoid NaN propagation
    }

    // For very small x, use recurrence relation to shift to larger values
    let mut z = x;
    let mut result = 0.0;

    // Use recurrence relation ψ(x) = ψ(x+1) - 1/x until x > 6
    #[allow(clippy::float_cmp, clippy::while_float)] // Safe: comparing against exact constant, finite iterations
    while z < 6.0 {
        result -= 1.0 / z;
        z += 1.0;
    }

    // Stirling's series approximation for z >= 6
    // ψ(z) ≈ ln(z) - 1/(2z) - 1/(12z²) + 1/(120z⁴) - 1/(252z⁶) + ...
    let z_inv = 1.0 / z;
    let z_sq_inv = z_inv * z_inv;

    result += 0.5f64.mul_add(-z_inv, z.ln()) - z_sq_inv / 12.0 + z_sq_inv * z_sq_inv / 120.0
        - z_sq_inv * z_sq_inv * z_sq_inv / 252.0;

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_digamma_positive_values() {
        // Test against known values
        // ψ(1) = -γ ≈ -0.5772
        let psi_1 = digamma(1.0);
        assert!((psi_1 - (-0.577_215_664_9)).abs() < 0.001);

        // ψ(2) = 1 - γ ≈ 0.4228
        let psi_2 = digamma(2.0);
        assert!((psi_2 - 0.422_784_335_1).abs() < 0.001);
    }

    #[test]
    fn test_digamma_large_values() {
        // For large x, ψ(x) ≈ ln(x) - 1/(2x)
        let x = 100.0;
        let psi = digamma(x);
        let approx = x.ln() - 0.5 / x;
        assert!((psi - approx).abs() < 0.01);
    }

    #[test]
    fn test_log_gamma() {
        // ln Γ(1) = 0
        assert!((log_gamma(1.0) - 0.0).abs() < 1e-10);

        // ln Γ(2) = 0
        assert!((log_gamma(2.0) - 0.0).abs() < 0.1);

        // ln Γ(n) = ln((n-1)!) for positive integers
        // ln Γ(5) = ln(4!) = ln(24)
        assert!((log_gamma(5.0) - 24.0_f64.ln()).abs() < 0.5);
    }

    #[test]
    fn test_log_beta() {
        // B(1, 1) = 1, so ln B(1, 1) = 0
        assert!((log_beta(1.0, 1.0) - 0.0).abs() < 0.1);

        // B(2, 2) = 1/6
        let expected = (1.0_f64 / 6.0).ln();
        assert!((log_beta(2.0, 2.0) - expected).abs() < 0.1);
    }
}
