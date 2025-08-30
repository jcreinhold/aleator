use super::polynomials::evaluate_polynomial;

/// High-accuracy digamma (ψ) function implementation ported from Boost Math library.
///
/// The digamma function is the logarithmic derivative of the gamma function:
/// ψ(x) = d/dx ln(Γ(x)) = Γ'(x) / Γ(x)
///
/// This implementation provides ~15+ decimal places accuracy for IEEE 754 double precision
/// using the same mathematical approach as the industry-standard Boost Math library.
///
/// # Algorithm
/// - Negative arguments: Uses reflection formula π/tan(π*remainder)
/// - \[0,1): Recurrence relation to shift to \[1,2\]
/// - \[1,2\]: High-precision rational approximation around the root
/// - \[2,10): Recurrence to reduce to \[1,2\]
/// - \[10,∞): Asymptotic expansion with optimized coefficients
///
/// # Performance & Accuracy
/// - Handles all edge cases including negative arguments and poles
/// - Optimized for IEEE 754 double precision (53-bit mantissa)
/// - Uses precision-tuned rational approximations and series coefficients
#[allow(clippy::while_float)]
pub fn digamma(x: f64) -> f64 {
    // Handle negative arguments using reflection formula
    if x <= -1.0 {
        // Reflect: x -> 1 - x
        let reflected_x = 1.0 - x;

        // Argument reduction for tan: get fractional part
        let remainder = reflected_x - reflected_x.floor();
        let remainder = if remainder > 0.5 { remainder - 1.0 } else { remainder };

        // Check for poles at negative integers
        if remainder.abs() < f64::EPSILON {
            return f64::NAN; // Pole at negative integers
        }

        // Reflection formula: ψ(x) = π/tan(π*remainder) + ψ(1-x)
        let pi_remainder = std::f64::consts::PI * remainder;
        let reflection_term = std::f64::consts::PI / pi_remainder.tan();
        return reflection_term + digamma(reflected_x);
    }

    if x == 0.0 {
        return f64::NAN; // Pole at zero
    }

    let mut result = 0.0;
    let mut current_x = x;

    // If we're above the threshold for asymptotic expansion, use it directly
    if current_x >= 10.0 {
        return digamma_asymptotic(current_x);
    }

    // Check for exact integer optimization
    if current_x.fract() == 0.0 && current_x > 0.0 {
        return digamma_integer(current_x as i32);
    }

    // Check for half-integer optimization
    let two_x = 2.0 * current_x;
    if two_x.fract() == 0.0 && current_x > 0.0 {
        return digamma_half_integer(current_x);
    }

    // If x > 2, reduce to the interval [1,2] using recurrence ψ(x+1) = ψ(x) + 1/x
    while current_x > 2.0 {
        current_x -= 1.0;
        result += 1.0 / current_x;
    }

    // If x < 1, use recurrence to shift to [1,2]: ψ(x) = ψ(x+1) - 1/x
    while current_x < 1.0 {
        result -= 1.0 / current_x;
        current_x += 1.0;
    }

    // Now current_x is in [1,2], use high-precision rational approximation
    result + digamma_1_2(current_x)
}

/// Asymptotic expansion for digamma when x >= 10.
///
/// Uses optimized Bernoulli number coefficients for maximum precision.
/// For large x: ψ(x) ≈ ln(x) - 1/(2x) - Σ B₂ₙ/(2n * x^(2n))
fn digamma_asymptotic(x: f64) -> f64 {
    // High-precision coefficients from Boost Math (53-bit precision)
    const COEFFS: [f64; 8] = [
        0.083_333_333_333_333_33,   // 1/12
        -0.008_333_333_333_333_333, // -1/120
        0.003_968_253_968_253_968,  // 1/252
        -0.004_166_666_666_666_667, // -1/240
        0.007_575_757_575_757_576,  // 5/660
        -0.021_092_796_092_796_094, // -691/32760
        0.083_333_333_333_333_33,   // 7/120
        -0.443_259_803_921_568_6,   // -3617/8160
    ];

    let x_inv = 1.0 / x;
    let x_inv_sq = x_inv * x_inv;

    // Start with ln(x) - 1/(2x)
    let mut result = 0.5f64.mul_add(-x_inv, x.ln());

    // Add series: -Σ B₂ₙ/(2n * x^(2n))
    let mut x_power = x_inv_sq;
    for &coeff in &COEFFS {
        result -= coeff * x_power;
        x_power *= x_inv_sq;
    }

    result
}

/// High-precision rational approximation for digamma on [1,2].
///
/// Uses the form: digamma(x) = (x - root) * (Y + R(x-1))
/// where root ≈ 1.46163214496836 is the positive root of digamma.
fn digamma_1_2(x: f64) -> f64 {
    // High-precision representation of the digamma root
    // This is split into multiple parts for numerical accuracy
    const ROOT1: f64 = 1_569_415_565.0 / 1_073_741_824.0; // Primary part
    const ROOT2: f64 = (381_566_830.0 / 1_073_741_824.0) / 1_073_741_824.0; // Secondary part
    const ROOT3: f64 = 9.016_312_093_258_695e-20; // Final part

    // Constant Y for the approximation
    const Y: f64 = 0.995_581_626_892_089_8;

    // Rational approximation coefficients P(x)/Q(x) optimized for 53-bit precision
    // Maximum deviation: 1.466e-18, Max error at double precision: 2.452e-17
    const P: [f64; 6] = [
        0.254_798_510_611_315_51,
        -0.325_550_311_868_044_9,
        -0.650_318_537_708_965_1,
        -0.289_191_264_447_747_84,
        -0.045_251_321_448_739_06,
        -0.002_071_332_116_774_595,
    ];

    const Q: [f64; 7] = [
        1.0,
        2.076_711_702_373_047,
        1.460_624_290_976_351_5,
        0.435_935_296_926_659_69,
        0.054_151_797_245_674_225,
        0.002_128_498_701_782_114_4,
        -5.578_984_132_167_551e-7,
    ];

    // Compute (x - root) with high precision
    let mut g = x - ROOT1;
    g -= ROOT2;
    g -= ROOT3;

    // Evaluate rational function R(x-1) = P(x-1)/Q(x-1)
    let z = x - 1.0;
    let p_val = evaluate_polynomial(&P, z);
    let q_val = evaluate_polynomial(&Q, z);
    let r = p_val / q_val;

    // Final result: (x - root) * (Y + R(x-1))
    g * (Y + r)
}

/// Optimized digamma computation for positive integers.
///
/// Uses the exact formula: ψ(n) = -γ + Σ(k=1 to n-1) 1/k
/// where γ is Euler's constant ≈ 0.57721566490153286060651209008
fn digamma_integer(n: i32) -> f64 {
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

    if n <= 0 {
        return f64::NAN; // Should not happen, but safety check
    }

    if n == 1 {
        return -EULER_GAMMA;
    }

    // ψ(n) = -γ + Σ(k=1 to n-1) 1/k
    let mut sum = 0.0;
    for k in 1..n {
        sum += 1.0 / f64::from(k);
    }

    sum - EULER_GAMMA
}

/// Optimized digamma computation for half-integers.
///
/// Uses the exact formula: ψ(n + 1/2) = -γ - 2*ln(2) + 2*Σ(k=1 to n) 1/(2k-1)
/// This covers cases like 0.5, 1.5, 2.5, etc.
fn digamma_half_integer(x: f64) -> f64 {
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
    const TWO_LN_2: f64 = 2.0 * std::f64::consts::LN_2;

    // x = n + 0.5 where n is a non-negative integer
    let n = (x - 0.5).round() as i32;

    if n < 0 {
        return f64::NAN; // Should not happen for positive x
    }

    if n == 0 {
        // ψ(1/2) = -γ - 2*ln(2)
        return -EULER_GAMMA - TWO_LN_2;
    }

    // ψ(n + 1/2) = -γ - 2*ln(2) + 2*Σ(k=1 to n) 1/(2k-1)
    let mut sum = 0.0;
    #[allow(clippy::arithmetic_side_effects)]
    for k in 1..=n {
        sum += 1.0 / f64::from(2 * k - 1);
    }

    2.0f64.mul_add(sum, -EULER_GAMMA - TWO_LN_2)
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
}
